"""Replay the frozen publication cohort, never reselect candidates from new outcomes."""

import argparse
from types import SimpleNamespace
from core import *
import run, prepare, dynamic, later, judge5, report


def preflight():
    gate(
        sha(X) == "a66710ac39d56e1e6ac6138e53787f2bd0cc2c97825a291a5caf6f97a54223df",
        "llama-server build",
    )
    gate(
        sha(X.parent / "libggml-cuda.so")
        == "15b3caad27901b07886f0b95116e1981d37c57d69d414abedd73e36e470ddbf7",
        "CUDA backend",
    )
    for piece in json.loads((ROOT / "results/weights.json").read_text()):
        gate(sha(MODEL.parent / piece["filename"]) == piece["sha256"], "GGUF checksum")
    sp.run(["sha256sum", "--check", "--quiet", "libraries.sha256"], cwd=W, check=True)
    gate(judge5.isolated('import numpy; assert numpy.__version__=="2.2.6"')[0], "judge unavailable")
    gate(not judge5.isolated("assert False")[0], "judge accepts errors")
    room()
    for mode in (None, {"Q4_ROUTE": "probe"}, {"Q4_GAP_BUILD": "1"}):
        for budget in (-1, 8192):
            server = later.intervention_server(dyn=mode, budget=budget)
            linked = sp.check_output(["ldd", str(X)], env=server.env, text=True)
            gate(
                "not found" not in linked
                and str(library_root(mode) / "lib/libllama.so.1") in linked,
                "graph linkage",
            )
            gate((str(later.BUDGET_LIB) in linked) == (budget > 0), "sampler linkage")


def params(j):
    cfg = j["cfg"]
    opt = (
        dict(k=int(cfg[1:3]), alpha=cfg.endswith("A"))
        if cfg.startswith("K")
        else dynamic.params(cfg)
    )
    budget = 8192 if j["strategy"] == "8192" else -1
    opt.update(tag="load-" + j["stage"] + "-" + cfg, budget=budget, effort="high")
    return opt


def routing(data, mode):
    if mode == "refit":
        dynamic.calibration(SimpleNamespace(split=lambda key: data[key]), 8, 16, False)
    else:
        tables = json.loads((ROOT / "results/calibration.json").read_text())
        dump("routes.json", dict(l=8, u=16, alpha=False, tables=tables, skip=True, target=12))
    print("Calibration mode", mode)


def bind(args):
    opt = dict(
        calibration=args.calibration,
        recipe=sha(CFG_LOCK),
        judge=os.environ["Q4_JUDGE_ID"],
        libraries=sha(W / "libraries.sha256"),
        calibration_file=sha(ROOT / "results/calibration.json"),
        code={p.name: sha(p) for p in E.glob("*.py")},
    )
    if (D / "identity.json").exists():
        gate(
            read("identity.json") == opt,
            "engine, settings, judge or harness changed. Use a fresh work directory.",
        )
    else:
        gate(not (D / "events.jsonl").exists(), "missing replay identity")
        dump("identity.json", opt)


def replay(groups, data, args):
    run.STATE.update(judge=sha(E / "judge5.py"), stage="init")
    run.ingest()
    jobs = [j for group in groups for _, j in group]
    run.schedule(jobs)
    gate(list(run.planned) == [j["key"] for j in jobs], "queue drift")
    run.cp()
    ready = False
    done = 0
    for i, group in enumerate(groups):
        pending = [(q, j) for q, j in group if j["key"] not in run.results]
        if not pending:
            continue
        checktime()
        first = group[0][1]
        stage = first["stage"]
        run.STATE["stage"] = stage
        if first["cfg"].startswith("D") and not ready:
            routing(data, args.calibration)
            ready = True
        if stage == "5" and not (D / "opened.json").exists():
            dump("opened.json", dict(lock=sha(CFG_LOCK), at=now(), primary="D7"))
        if len(pending) != len(group):
            # A resumed load includes a new server warm-up.
            append("interruptions.jsonl", dict(group=i, config=first["cfg"], pending=len(pending)))
            print("Resuming a partial load. Timings can diverge.", flush=True)
        wait_load()
        opt = params(first)
        factory = later.intervention_server if opt["budget"] > 0 else Server
        with factory(**opt) as server:
            warm(server)
            if server.cfg["dyn"]:
                dynamic.reset(server)
            for q, j in pending:
                x = run.case(server, q, j["cfg"], stage, j["strategy"], j["seed"], j["key"])
                if x["stop"] == "timeout":
                    time.sleep(1)
                    warm(server)
            validate(server)
        done += 1
        run.cp()
        print(f"Load {i + 1}/{len(groups)} committed {len(run.results)}", flush=True)
        if args.max_loads and done >= args.max_loads and len(run.results) < len(jobs):
            print("Partial results only. Repeat command to continue.")
            return
    gate(list(run.results) == list(run.planned), "incomplete or unordered run")
    dynamic.summarize(run.results)
    report.finalize(run.results)
    dump("complete.json", dict(committed=len(run.results), at=now()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    how = p.add_mutually_exclusive_group()
    how.add_argument(
        "--check-runtime",
        action="store_true",
        help="verify supplied artifacts, linkage and isolated judge without starting a server",
    )
    how.add_argument(
        "--run", action="store_true", help="start real local inference and isolated evaluation"
    )
    p.add_argument("--calibration", choices=("published", "refit"), default="published")
    p.add_argument(
        "--max-loads",
        type=int,
        default=0,
        help="optional limit per invocation, zero means full replay",
    )
    args = p.parse_args()
    gate(args.max_loads >= 0, "negative limit")
    data, groups = prepare.read_plan()
    prepare.verify_plan(groups)
    if args.check_runtime:
        D.mkdir(exist_ok=True)
        with init():
            preflight()
        print("Runtime checks passed. No inference.")
        return
    if not args.run:
        print("Dry run. No inference or code execution.")
        return
    D.mkdir(exist_ok=True)
    with init():
        checktime()
        for sub in ("answers", "payloads", "routes"):
            (D / sub).mkdir(exist_ok=True)
        preflight()
        bind(args)
        replay(groups, data, args)


if __name__ == "__main__":
    try:
        main()
    except Stop as e:
        raise SystemExit("Stopped: " + str(e))
