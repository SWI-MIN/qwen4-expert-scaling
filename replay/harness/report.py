"""The original matrix code plus locked paired comparisons and fresh response metrics."""

from metrics import *
import gzip


def validation(results):
    final = [x for x in results.values() if x["stage"] == "5"]

    def sample(k, m="high"):
        return [x for x in final if x["cfg"] == k and x["strategy"] == m]

    def test(a, b):
        gate(len(a) == len(b) == 200, "validation coverage")
        return dict(
            diff_pp=(score(a) - score(b)) / 2,
            ci=boot(a, b),
            p=mcnemar(b, a),
            correct=score(a),
            ref=score(b),
            n=200,
        )

    keep = ["K08", "D7", "K12", "D2", "D3", "K16"]
    families = [
        {"D7": test(sample("D7"), sample("K08"))},
        {k: test(sample(k), sample("K08")) for k in keep[1:]},
        {k: test(sample(k, "8192"), sample(k)) for k in keep},
    ]
    for group in families:
        adj = holm({k: v["p"] for k, v in group.items()})
        for k, v in group.items():
            v["adjusted_p"] = adj[k]
    return families


def export(results):
    ids, seed_ids, families = {}, {}, {}

    def anon(idx, v):
        return idx.setdefault(v, len(idx) + 1)

    with (D / "trials.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "stage split config strategy item seed_id family domain level correct stop input generated think seconds budget_hit".split()
        )
        for x in results.values():
            c = x["cfg"]
            label = (
                c
                if c.startswith("D")
                else "Top-" + str(int(c[1:3])) + ("+A" if c.endswith("A") else "")
            )
            sp = "repeat" if x["split"] == "main" and x["seed"] >= 20361226 else x["split"]
            hit = ""
            if x["strategy"] == "8192":
                with gzip.open(D / x["path"]) as a:
                    hit = int(any(y["budget_hit"] for y in json.load(a)["calls"]))
            w.writerow(
                [
                    x["stage"],
                    sp,
                    label,
                    x["strategy"],
                    anon(ids, x["id"]),
                    anon(seed_ids, x["seed"]),
                    anon(families, x["family"]),
                    x["c"],
                    x["level"],
                    int(x["ok"]),
                    x["stop"],
                    x["input"],
                    x["generated"],
                    x["think"],
                    x["seconds"],
                    hit,
                ]
            )


def finalize(results):
    gate(len(results) == 30444, "incomplete")
    for stage in ("2", "3", "4", "5", "4p"):
        tables(results, stage, True)
    merged = {k: dict(x, stage="23") for k, x in results.items() if x["stage"] in ("2", "3")}
    tables(merged, "23", True)
    dump("validation.json", validation(results))
    export(results)
    print("Fresh results written in Q4_WORK/run. The reference release is untouched.")
