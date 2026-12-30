from judge5 import *
import pyarrow.parquet as pq, ast, random, concurrent.futures, gzip
import pilot

old = Z
prior = pilot.build()
seen = {q["id"] for q in prior}


def available():
    used = set()
    for kind in ("he", "mb"):
        for x in pq.read_table(old / kind).to_pylist():
            uid = kind + "-" + str(x["task_id"]).split("/")[-1]
            if uid in seen:
                continue
            if kind == "he":
                ref = x["prompt"] + x["canonical_solution"]
                fn = x["entry_point"]
                test = x["test"] + "\ncheck(" + fn + ")\n"
                prompt = x["prompt"]
            else:
                ref = "\n".join(x.get("test_imports") or []) + "\n" + x["code"]
                test = x["test"]
                prompt = x["prompt"] + "\nExamples:\n" + "\n".join(x["test_list"][:3])
                fn = next((m for m in re.findall(r"def\s+(\w+)\(", ref) if m + "(" in test), "")
            if (
                not fn
                or fn in used
                or any("def " + fn + "(" in q["prompt"] or fn + "(" in q["prompt"] for q in prior)
            ):
                continue
            try:
                tree = ast.parse(ref)
            except SyntaxError:
                continue
            used.add(fn)
            complexity = sum(
                1
                + int(
                    isinstance(
                        z, (ast.For, ast.While, ast.If, ast.comprehension, ast.Lambda, ast.Try)
                    )
                )
                * 8
                for z in ast.walk(tree)
            )
            yield dict(
                id=uid, source=kind, prompt=prompt, fn=fn, test=test, ref=ref, cost=complexity
            )
