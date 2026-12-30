"""Recompute v1.2 tables from archived binary grades. No model, network or dependencies."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
MODELS = ["gpt-6-luna", "gpt-6.3-astra", "Top-8", "Top-12"]
QWEN = MODELS[2:] + ["Top-16", "D2", "D3", "D7"]


def read(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def counts(rows):
    return [sum(int(r[m]) for r in rows) for m in MODELS]


def print_row(name, rows):
    gains = sum(r["Top-12"] > r["Top-8"] for r in rows)
    losses = sum(r["Top-12"] < r["Top-8"] for r in rows)
    print(name, len(rows), *counts(rows), gains, losses, sep="\t")


def main():
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled.")
    data = read("closed_book.csv")
    lookup = {r["item"]: r for r in data}
    assert len(data) == len(lookup) == 1200
    assert all(r[m] in {"0", "1"} for r in data for m in MODELS)
    history = {}
    for x in read("trials.csv"):
        if x["strategy"] != "high" or x["config"] not in QWEN:
            continue
        if (x["stage"], x["split"]) not in {("2", "main"), ("3", "main"), ("5", "sealed")}:
            continue
        i, m = x["item"], x["config"]
        assert (i, m) not in history
        history[i, m] = x["correct"]
        assert all(x[k] == lookup[i][k] for k in ["split", "domain", "level"])
        if m in MODELS:
            assert x["correct"] == lookup[i][m]
    assert len(history) == 7200
    print("Group", "N", *MODELS, "K12 gains", "K12 losses", sep="\t")
    for split, scale, expected in [("main", 10, [853, 956, 864, 887]), ("sealed", 2, [172, 193, 176, 181])]:
        rows = [r for r in data if r["split"] == split]
        assert len(rows) == scale * 100 and counts(rows) == expected
        print_row(split, rows)
        print_row("No C9", [r for r in rows if r["domain"] != "9"])
        for d in range(1, 11):
            subset = [r for r in rows if int(r["domain"]) == d]
            assert len(subset) == 10 * scale
            print_row(f"C{d}", subset)
        for level in range(4):
            print_row(f"L{level}", [r for r in rows if int(r["level"]) == level])
        for a, b in [(MODELS[1], MODELS[0]), ("Top-8", MODELS[0]), ("Top-12", MODELS[0]), (MODELS[1], "Top-12")]:
            print(a, b, "first-only / second-only", sum(r[a] > r[b] for r in rows),
                  sum(r[a] < r[b] for r in rows))
    rows = [r for r in data if r["split"] == "main"]
    four = {r["item"] for r in rows if not any(int(r[m]) for m in MODELS)}
    eight = {i for i in four if not any(int(history[i, m]) for m in QWEN)}
    audit = read("common_misses.csv")
    assert len(four) == 33 and len(eight) == len(audit) == 27
    assert eight == {r["item"] for r in audit}
    assert all(r["strict_fails"] == "8" and r["domain"] == lookup[r["item"]]["domain"] for r in audit)
    print("Audit classes", Counter(r["finding"] for r in audit))
    code = [r for r in audit if r["kind"] == "code"]
    assert len(code) == 13 and all(r["reference_pass"] == "1" for r in code)
    assert sum(int(r["submissions_passing_examples"]) for r in code) == 102
    assert sum(int(r["non_single_letter"] or 0) for r in audit) == 16
    exclude = {r["item"] for r in audit if r["finding"] in {"key", "test"}}
    assert len(exclude) == 6
    print_row("Sensitivity only", [r for r in rows if r["item"] not in exclude])
    for r in read("main.csv"):
        if r["config"] in {"Top-8", "Top-12", "D7"}:
            print(r["config"], "repeat comparisons, flips, affected items",
                  r["repeat_n"], r["repeat_flips"], r["changed_items"])


if __name__ == "__main__":
    main()
