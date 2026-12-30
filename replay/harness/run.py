"""No calendar cutoff. One in-flight request. A commit is a durable event referring to verified artifacts."""

from core import *
from judge5 import evaluate, agent_step
import gzip, csv, collections, math, statistics, traceback
from pathlib import Path
import numpy as np

STATE = {}
results = {}
attempts = collections.Counter()
planned = {}
seq = 0
current = None
nextkey = None


def enc(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def blob(file, data):
    p = D / file
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(gzip.compress(enc(data), compresslevel=4))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    return sha(p)


def register(typ, **kw):
    global seq
    seq += 1
    append("events.jsonl", dict(seq=seq, type=typ, **kw))


def cp():
    dump(
        "checkpoint.json",
        dict(
            at=now(),
            run_id=I,
            stage=STATE.get("stage"),
            seq=seq,
            inflight=current,
            committed=len(results),
            last=next(reversed(results), None),
            attempts=attempts.get(current["key"], 0) if current else 0,
            stop=(D / "STOP").exists(),
            pending=[k for k in attempts if k not in results],
            withdrawn=STATE.get("out", {}),
            validation_open=(D / "opened.json").exists(),
            remaining=len(planned) - len(results),
        ),
    )


def progress(label, update=False):
    print(now(), label, len(results), flush=True)


def ingest():
    global seq
    commits = {}
    for ev in rows("events.jsonl"):
        gate(ev["seq"] == seq + 1, "sequence gap")
        seq += 1
        if ev["type"] == "start":
            attempts[ev["key"]] += 1
        if ev["type"] == "commit":
            gate(ev["key"] not in commits, "duplicate commit")
            commits[ev["key"]] = ev["digest"]
    for x in rows("results.jsonl"):
        x.pop("at", None)
        k = x["key"]
        if k in commits and digest(enc(x)) == commits[k]:
            gate(k not in results and sha(D / x["path"]) == x["sha"], "artifact")
            results[k] = x
    gate(len(results) == len(commits), "unrecoverable commit")
    for x in rows("queue.jsonl"):
        k = x["key"]
        gate(k not in planned, "queue duplicate")
        planned[k] = x
    gate(results.keys() <= planned.keys(), "unplanned submission")


def query(s, q, tag, seed, turn, history, remaining):
    global current
    checktime()
    # The original stage controller wrapped each request, including agent continuations.
    if s.cfg["dyn"]:
        import dynamic

        dynamic.reset(s, seed + turn)
    text = (
        template(s, q["prompt"])
        if not history
        else s.call(
            "apply-template",
            dict(
                messages=[dict(role="user", content=q["prompt"])] + history,
                reasoning_effort=s.cfg["effort"],
                chat_template_kwargs=dict(enable_thinking=True, reasoning_effort=s.cfg["effort"]),
            ),
        )["prompt"]
    )
    if q.get("pressure"):
        from later import pressure_tokens

        tokens = pressure_tokens(s, q, text)
    else:
        tokens = tok(s, text)
    p = len(tokens)
    end = tok(s, "</think>")
    gate(len(end) == 1 and text.endswith("<think>"), "template/stop")
    tag = tag + "-t" + str(turn)
    args = dict(PARAMS, seed=seed)
    if s.cfg["budget"] > 0:
        from later import budget_args, check_budget

        args.update(budget_args(s))
    meta = dict(
        tag=tag,
        turn=turn,
        p=p,
        ctx=C,
        reserve=0,
        available=C - p,
        prompt_sha=digest(enc(tokens)),
        config=s.cfg["tag"],
        payload=args,
    )
    append("requests.jsonl", dict(**meta, phase="start", key=current["key"]))
    s.active = tag
    s.latest = 0
    start = time.monotonic()
    if p >= C or remaining <= 0:
        o = dict(stop_type="input" if p >= C else "timeout", tokens_predicted=0, truncated=False)
        ids = []
        raw = ""
        first = None
        wall = 0
    else:
        o, ids, raw, first, wall = stream(s, dict(args, prompt=tokens), remaining, closing=end)
        if s.cfg["budget"] > 0:
            check_budget(s, o)
    n = o["tokens_predicted"]
    stop = o["stop_type"]
    reason = stop if stop in ("timeout", "input") else classify(stop, o.get("truncated"), n, p, C)
    if stop not in ("timeout", "input"):
        gate(
            o["tokens_evaluated"] == p == o["timings"]["prompt_n"] and o["timings"]["cache_n"] == 0,
            "input truncation/reuse",
        )
        for name in [
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "presence_penalty",
            "repeat_penalty",
            "seed",
            "n_predict",
        ]:
            gate(abs(args[name] - o["generation_settings"][name]) < 1e-5, "sampling " + name)
    gate(reason != "unknown", "unknown stop " + str((stop, p, n)))
    thought, final = split_answer(raw, ids, end, n)
    if "thought_n" in o:
        thought, final = o["thought_n"], o["answer"]
    if reason == "timeout":
        final = ""
    if ids and reason == "eos":
        final = final.removesuffix(
            {
                248044: "<|endoftext|>",
                248046: "<|im_end|>",
                248063: "<|fim_pad|>",
                248064: "<|repo_name|>",
                248065: "<|file_sep|>",
            }.get(ids[-1], "")
        ).strip()
    m = o.get("timings", {})
    ctr = int("thought_n" in o) + int(reason == "eos" and n > 0)
    meta.update(
        generated=n,
        think=thought if p < C else None,
        stop=reason,
        raw_stop=stop,
        truncated=o.get("truncated"),
        first=first,
        seconds=wall,
        after=p + n,
        control=ctr,
        answer_n=None if thought is None else max(0, n - thought - ctr),
        answer=final,
        closed="thought_n" in o or "</think>" in raw,
        timings=m,
        budget=s.cfg["budget"],
        budget_hit=s.cfg["budget"] >= 0 and thought is not None and thought >= s.cfg["budget"],
        raw=raw,
        ids_returned=len(ids),
        end_token=end,
        settings=o.get("generation_settings"),
    )
    if s.cfg["dyn"]:
        from dynamic import snapshot

        meta["route"] = snapshot(s, tag)
    blob("payloads/" + tag + ".json.gz", dict(**meta, rendered=text))
    append(
        "requests.jsonl",
        dict(
            phase="finish",
            **{k: v for k, v in meta.items() if k not in ["settings", "raw", "answer", "route"]},
        ),
    )
    current.update(turn=turn, state="received", raw=tag)
    cp()
    return meta


def case(s, q, cfg, stage, strategy, seed, k):
    global current
    checktime()
    prior = D / "answers" / (k + ".response.gz")
    attempts[k] += 1
    tag = k + "-a" + str(attempts[k])
    current = dict(key=k, attempt=attempts[k], turn=0, state="started")
    register("start", **current)
    cp()
    if len(results) % 10 == 0:
        progress("執行 " + stage + " " + cfg + " " + strategy)
    began = time.monotonic()
    toolsecs = 0
    if prior.is_file():
        data = json.load(gzip.open(prior))
        calls = data["calls"]
        state = data["state"]
        toolsecs = data["tools"]
        register("grade_only", key=k)
    else:
        state = "start"
        calls = []
        history = []
        for turn in range(1, 7):
            checktime()
            while s.low:
                s.check()
                time.sleep(0.3)
            m = query(s, q, tag, seed, turn, history, 3600 - time.monotonic() + began)
            calls.append(m)
            if q["kind"] != "agent" or m["stop"] != "eos" or not m["answer"]:
                break
            start = time.monotonic()
            prev = state
            state, tool = agent_step(q, state, m["answer"])
            toolsecs += time.monotonic() - start
            append(
                "tools.jsonl",
                dict(
                    key=k,
                    tag=tag,
                    turn=turn,
                    before=prev,
                    after=state,
                    call=m["answer"],
                    result=tool,
                    seconds=time.monotonic() - start,
                ),
            )
            if state in ("done", "wrong"):
                break
            history.extend(
                [
                    dict(role="assistant", content=m["answer"]),
                    dict(
                        role="user",
                        content="Simulated tool result: "
                        + json.dumps(tool, ensure_ascii=False)
                        + "\nContinue with one JSON object per the initial protocol.",
                    ),
                ]
            )
        blob(prior, dict(calls=calls, state=state, tools=toolsecs))
    current.update(state="grading", path=prior.name)
    cp()
    checktime()
    m = calls[-1]
    final = m["answer"]
    stop = m["stop"]
    if stop == "eos" and not final:
        stop = "no_answer"
    if stop == "eos" and q["kind"] == "agent" and state not in ("done", "wrong"):
        stop = "steps"
    t0 = time.monotonic()
    ok, detail = (state == "done", state) if q["kind"] == "agent" else evaluate(q, final)
    grading = time.monotonic() - t0
    cnt = sum(x["generated"] for x in calls)
    thought = None if any(x["think"] is None for x in calls) else sum(x["think"] for x in calls)
    elapsed = sum(x["seconds"] for x in calls) + toolsecs
    res = dict(
        key=k,
        path=str(prior.relative_to(D)),
        sha=sha(prior),
        cfg=cfg,
        stage=stage,
        strategy=strategy,
        seed=seed,
        attempt=attempts[k],
        id=q["id"],
        c=q["c"],
        level=q["level"],
        sub=q["sub"],
        family=q["family"],
        split=q["split"],
        ok=bool(ok and stop == "eos"),
        content_ok=bool(ok),
        stop=stop,
        generated=cnt,
        think=thought,
        seconds=elapsed,
        ttft=calls[0]["first"],
        turns=len(calls),
        input=sum(x["p"] for x in calls),
        log=s.path.name,
        detail=detail,
        minfree=s.minfree,
        grade_s=grading,
        tool_s=toolsecs,
    )
    checktime()
    append(
        "grades.jsonl",
        dict(
            key=k,
            attempt=attempts[k],
            detail=detail,
            ok=res["ok"],
            grade_s=grading,
            judge=STATE["judge"],
        ),
    )
    for x in calls:
        tm = x["timings"]
        with open(D / "performance.csv", "a") as f:
            csv.writer(f).writerow(
                [
                    now(),
                    k,
                    x["tag"],
                    x["turn"],
                    x["p"],
                    x["generated"],
                    x["first"],
                    x["seconds"],
                    tm.get("prompt_per_second"),
                    tm.get("predicted_per_second"),
                    grading,
                    toolsecs,
                    elapsed,
                ]
            )
    append(
        "routing.jsonl",
        dict(
            key=k,
            config=cfg,
            log=s.path.name,
            fixed_k=s.cfg["k"] if not s.cfg["dyn"] else None,
            per_turn=[x.get("route") for x in calls] if s.cfg["dyn"] else None,
        ),
    )
    append("results.jsonl", res)
    register("commit", key=k, digest=digest(enc(res)))
    results[k] = res
    current = None
    s.active = "idle"
    cp()
    if len(results) == 1 or len(results) % 100 == 0:
        progress("已提交 " + stage + " " + cfg, True)
    return res


def makejob(stage, cfg, q, strategy="high", rep=0):
    seed = q["seed"] + 100000 * rep
    key = f"{stage}-{cfg}-{strategy}-{q['id']}-{seed}"
    return dict(key=key, id=q["id"], cfg=cfg, stage=stage, seed=seed, strategy=strategy, rep=rep)


def schedule(jobs):
    fresh = []
    for j in jobs:
        k = j["key"]
        if k in planned:
            gate(all(planned[k][a] == v for a, v in j.items()), "queue drift")
        else:
            fresh.append(enc(j) + b"\n")
            planned[k] = j
    if fresh:
        with open(D / "queue.jsonl", "ab") as f:
            f.writelines(fresh)
            f.flush()
            os.fsync(f.fileno())
