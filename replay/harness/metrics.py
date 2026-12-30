from core import *
import collections, math, statistics, io, csv
import numpy as np


def invalid(x):
    return x["stop"] in ("context", "timeout", "no_answer", "steps")


def score(a):
    return sum(x["ok"] for x in a)


def flag(x):
    t = x["think"] or 0
    return (t > 16384, t > 32768, t > 16384 and not x["ok"], invalid(x))


def counts(a):
    return [sum(flag(x)[i] for x in a) for i in range(4)]


def trigger(a, b):
    c = counts(a)
    r = counts(b)
    n = len(a)
    if n == 20:
        return [i for i, m in enumerate([16, 10, 6, 5]) if c[i] >= m]
    assert n == 100
    return ([4] if c[0] >= 30 and c[0] - r[0] >= 20 else []) + (
        [5] if c[3] >= 10 and c[3] - r[3] >= 5 else []
    )


def confirm(hits, a, b):
    assert len(a) == len(b) == 20
    c = counts(a)
    r = counts(b)
    return [
        i
        for i in hits
        if (j := [0, 1, 2, 3, 0, 3][i]) >= 0
        and c[j] >= [16, 10, 6, 5, 6, 2][i]
        and c[j] - r[j] >= (1 if j == 3 else 4)
    ]


def mcnemar(a, b):
    assert [(x["id"], x["seed"]) for x in a] == [(x["id"], x["seed"]) for x in b]
    loss = sum(y["ok"] and not x["ok"] for x, y in zip(a, b))
    win = sum(x["ok"] and not y["ok"] for x, y in zip(a, b))
    n = loss + win
    return sum(math.comb(n, j) for j in range(loss, n + 1)) / 2**n


def holm(values):
    out = {}
    mx = 0
    for i, key in enumerate(sorted(values, key=values.get)):
        mx = max(mx, values[key] * (len(values) - i))
        out[key] = min(1, mx)
    return out


def pct(a, n):
    return round(a / n, 6) if n else None


def macro(a):
    return statistics.mean(
        statistics.mean(int(y["ok"]) for y in a if y["c"] == c) for c in range(1, 11)
    )


def efficiency(a):
    ts = [x["think"] for x in a if x["think"] is not None]
    return [
        len(a),
        score(a),
        pct(score(a), len(a)),
        *(list(np.percentile(ts, [50, 95, 99])) if ts else [None] * 3),
        pct(sum(x["generated"] for x in a), score(a)),
        pct(sum(x["seconds"] for x in a), score(a)),
        *counts(a),
        len(a) - len(ts),
        sum(x["stop"] == "context" for x in a),
        sum(x["stop"] == "timeout" for x in a),
        sum(x["content_ok"] for x in a),
        sum(x["generated"] for x in a),
        sum(x["seconds"] for x in a),
        pct(counts(a)[0], len(ts)),
        pct(counts(a)[2], len(ts)),
        pct(sum(x["stop"] == "context" for x in a), sum(x["generated"] > 0 for x in a)),
        sum(t > 8192 for t in ts),
        sum(t > 65536 for t in ts),
    ]


def boot(a, b, cluster=False):
    groups = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for x, y in zip(a, b):
        slot = groups[(x["level"], x["c"])][x["family"] if cluster else x["id"]]
        slot[0] += int(x["ok"]) - int(y["ok"])
        slot[1] += 1
    r = np.random.default_rng(20261226)
    s = np.zeros((2000, 2))
    for vals in groups.values():
        v = np.array(list(vals.values()))
        s += v[r.integers(0, len(v), (2000, len(v)))].sum(axis=1)
    return list(np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5]))


def csvout(path, rows_):
    f = io.StringIO()
    csv.writer(f).writerows(rows_)
    dump(path, f.getvalue())


def tables(res, stage, full=False):
    data = [x for x in res.values() if x["stage"] == stage and x["split"] != "confirm"]
    if stage == "5" and not full:
        return
    target = D / ("tables-" + stage)
    target.mkdir(exist_ok=True)
    by = collections.defaultdict(dict)
    for x in data:
        by[x["cfg"] + "_" + x["strategy"]][(x["id"], x["seed"])] = x
    mat = [
        [
            "config",
            "split",
            "difficulty",
            "domain",
            "n",
            "correct",
            "rate",
            "unique_ids",
            "flips",
            "paired_all_domains_macro",
        ]
    ]
    eff = [
        mat[0][:4]
        + [
            "n",
            "correct",
            "rate",
            "think_p50",
            "p95",
            "p99",
            "tokens_per_correct",
            "seconds_per_correct",
            "very_long",
            "severe",
            "wasted",
            "incomplete",
            "think_na",
            "context",
            "timeout",
            "content_correct",
            "generated",
            "seconds",
            "very_long_rate",
            "wasted_rate",
            "context_rate",
            "long",
            "extreme",
            "rescued",
            "eligible",
            "rescue_rate",
            "reverse",
        ]
    ]
    pair = [
        [
            "subject",
            "reference",
            "split",
            "domain",
            "pairs",
            "change_pp",
            "gains",
            "losses",
            "both_correct",
            "both_wrong",
            "delta_tokens",
            "delta_seconds",
            "low95",
            "high95",
            "family_low",
            "family_high",
        ]
    ]
    base = by.get("K08_high", {})
    common = set.intersection(*(set(m) for m in by.values())) if by else set()

    def strata(x):
        if stage in ("2", "3", "23") and x["seed"] >= 20361226:
            return "repeat"
        return x["split"]

    for label, m in by.items():
        groups = collections.defaultdict(list)
        for x in m.values():
            for c in (0, x["c"]):
                for l in (-1, x["level"]):
                    groups[strata(x), l, c].append(x)
        for (part, l, c), a in groups.items():
            q = collections.defaultdict(set)
            for x in a:
                q[x["id"]].add(x["ok"])
            sample = [x for x in a if (x["id"], x["seed"]) in common]
            avg = (
                macro(sample)
                if not c and l < 0 and len({x["c"] for x in sample}) == 10 and full
                else None
            )
            mat.append(
                [
                    label,
                    part,
                    l,
                    c,
                    len(a),
                    score(a),
                    pct(score(a), len(a)),
                    len(q),
                    sum(len(z) > 1 for z in q.values()),
                    avg,
                ]
            )
            ab = [(x, base[x["id"], x["seed"]]) for x in a if (x["id"], x["seed"]) in base]
            eligible = sum(y["stop"] == "context" and not y["ok"] for x, y in ab)
            rescued = sum(y["stop"] == "context" and x["ok"] for x, y in ab)
            eff.append(
                [label, part, l, c]
                + efficiency(a)
                + [
                    rescued,
                    eligible,
                    pct(rescued, eligible),
                    sum(x["stop"] == "context" and y["ok"] for x, y in ab),
                ]
            )
    for label, m in by.items():
        cfg, strategy = label.split("_")
        refs = ["K08_high"]
        if strategy != "high":
            refs.append(cfg + "_high")
        elif cfg.startswith("K"):
            j = CFG.index(cfg)
            if j > 0:
                refs.append(CFG[max(0, j - 2)] + "_high")
            if cfg.endswith("A"):
                refs.append(cfg[:-1] + "_high")
        else:
            refs += list(by)
        for ref in sorted(set(refs) & set(by) - {label}):
            n = by[ref]
            common_keys = sorted(m.keys() & n.keys())
            for split_ in sorted({strata(m[k]) for k in common_keys}):
                for c in range(11):
                    keys = [
                        k for k in common_keys if strata(m[k]) == split_ and c in (0, m[k]["c"])
                    ]
                    if not keys:
                        continue
                    a = [m[k] for k in keys]
                    b = [n[k] for k in keys]
                    gains = sum(x["ok"] and not y["ok"] for x, y in zip(a, b))
                    losses = gains - score(a) + score(b)
                    interval = boot(a, b) + boot(a, b, True) if full else [None] * 4
                    pair.append(
                        [
                            label,
                            ref,
                            split_,
                            c,
                            len(a),
                            100 * (gains - losses) / len(a),
                            gains,
                            losses,
                            score(a) - gains,
                            len(a) - score(a) - losses,
                            sum(x["generated"] - y["generated"] for x, y in zip(a, b)) / len(a),
                            sum(x["seconds"] - y["seconds"] for x, y in zip(a, b)) / len(a),
                        ]
                        + interval
                    )
    for name, table in zip(["5.1", "5.2", "5.3"], [mat, pair, eff]):
        csvout(target / (name + ".csv"), table)
    dump(
        target / "index.json",
        dict(
            at=now(),
            stage=stage,
            run_id=I,
            full=full,
            revision=3,
            sha=sha(E / "metrics.py"),
            keys=[x["key"] for x in data],
            pairing="id + seed",
            common=len(common),
            analysis="No ranking from partial results. Domain 0 all, level -1 all. Blank N/A.",
        ),
    )
