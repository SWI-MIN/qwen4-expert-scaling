"""Fetch only declared task sources. Build the original item order and verify before inference."""

from core import *
import csv, gzip, collections, urllib.parse


def fetch(download=False):
    sources = json.loads((ROOT / "results/sources.json").read_text())
    Z.mkdir(exist_ok=True)
    for key, v in sources.items():
        if key == "ifdata":  # inventoried but unused
            continue
        gate(re.fullmatch(r"[a-zA-Z0-9_-]+", key), "bad source key")
        path = Z / key
        if not path.exists() and download:
            u = urllib.parse.urlsplit(v["url"])
            gate(
                u.scheme == "https"
                and u.netloc == "huggingface.co"
                and u.path.startswith("/datasets/"),
                "unexpected source host",
            )
            part = path.with_suffix(".part")
            sp.run(
                [
                    "curl",
                    "-q",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "3",
                    "--max-time",
                    "150",
                    "--max-filesize",
                    "80000000",
                    "-o",
                    str(part),
                    v["url"],
                ],
                check=True,
            )
            gate(sha(part) == v["sha"], "upstream changed: " + key)
            part.replace(path)
        gate(path.is_file() and sha(path) == v["sha"], "missing or modified input: " + key)
    print("29 pinned source files verified")


def canonical(obj):
    return digest(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())


def build():
    import bank, later
    from pool import prior

    cfg = json.loads(CFG_LOCK.read_text())
    data, rep = bank.build()
    gate(canonical(rep) == cfg["repeat_digest"], "repeat order")
    pool = list(data["main"].values())
    for q in prior:
        c = {"he": 1, "mb": 1, "gs": 3, "math": 3, "bf": 9, "zh": 7}[q["kind"]]
        q.update(c=c, level=-2, sub="pilot", family=q["id"])
        if c == 1:
            q.update(kind="code", answer="tests")
        elif c == 9:
            q.update(
                kind="agent", fn=q["func"], mode="call", schema=dict(parameters=dict(required=[]))
            )
        else:
            q.update(kind="num")
        pool.append(q)
    old = [
        dict(pool[i], split="historical", id="old-" + pool[i]["id"])
        for i in cfg["history_positions"]
    ]
    data["historical"] = {q["id"]: q for q in old}
    data["pressure"] = {q["id"]: q for q in later.pressure()}
    gate(list(cfg["digests"]) == list(data), "split order")
    for name, items in data.items():
        gate(canonical(items) == cfg["digests"][name], "canonical mismatch " + name)
        print(name, len(items), "verified")
    dest = WORK / "questions.json.gz"
    tmp = WORK / "questions.partial"
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f, ensure_ascii=False)
    tmp.replace(dest)


def read_plan():
    import run

    cfg = json.loads(CFG_LOCK.read_text())
    with gzip.open(WORK / "questions.json.gz", "rt") as f:
        data = json.load(f)
    gate(list(data) == list(cfg["digests"]), "split order changed")
    items = []
    for name, part in data.items():
        gate(canonical(part) == cfg["digests"][name], "split drift " + name)
        items.extend(part.values())
    f = E.parent / "loads.csv"
    gate(sha(f) == cfg["load_sha256"], "plan checksum")
    groups = []
    with f.open() as stream:
        for row in csv.DictReader(stream):
            group = []
            for idx in row["positions"].split():
                q = items[int(idx)]
                job = run.makejob(
                    row["stage"], row["profile"], q, row["strategy"], int(row["repeat"])
                )
                group.append((q, job))
            groups.append(group)
    return data, groups


def verify_plan(groups):
    # Public metrics are consulted for this audit only. Inference dispatch uses loads.csv.
    seen = set()
    items = {}
    seeds = {}
    families = {}
    with (ROOT / "results/trials.csv").open() as f:
        for (q, j), x in zip((pair for g in groups for pair in g), csv.DictReader(f), strict=True):
            c = j["cfg"]
            label = (
                c
                if c.startswith("D")
                else "Top-" + str(int(c[1:3])) + ("+A" if c.endswith("A") else "")
            )
            gate(
                (x["stage"], x["strategy"], x["config"], x["split"])
                == (j["stage"], j["strategy"], label, "repeat" if j["rep"] else q["split"]),
                "schedule mismatch",
            )
            gate((int(x["domain"]), int(x["level"])) == (q["c"], q["level"]), "stratum mismatch")
            for ids, val, col in (
                (items, q["id"], "item"),
                (seeds, j["seed"], "seed_id"),
                (families, q["family"], "family"),
            ):
                gate(ids.setdefault(val, len(ids) + 1) == int(x[col]), col + " mismatch")
            gate(j["key"] not in seen, "duplicate job")
            seen.add(j["key"])
    gate(len(seen) == 30444 and len(groups) == 1406, "coverage")
    print("Verified 30,444 scheduled responses across 1,406 server loads")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing sources after reviewing upstream terms",
    )
    args = parser.parse_args()
    fetch(args.fetch)
    build()
    verify_plan(read_plan()[1])
