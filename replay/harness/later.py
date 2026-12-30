from core import *


def pressure():
    out = []
    for j in (0, 1, 4, 5, 8, 9):
        mode = j // 4
        for n in (1024, 131072, C - 4096):
            rng = random.Random(32000 + j)
            a, b, c = rng.sample(range(1100, 9899), 3)
            facts = [
                ["ID VERA = " + str(a), "ID BERTA = " + str(b), "ID LUNA = " + str(c)],
                [
                    "VERA points to K" + str(a),
                    "K" + str(a) + " points to K" + str(b),
                    "K" + str(b) + " has value " + str(c),
                ],
                ["VERA approved " + str(a), "VERA rejected " + str(b), "VERA approved " + str(c)],
            ][mode]
            question = [
                "What is the ID value of VERA?",
                "Follow both pointers from VERA to the final value. What is it?",
                "Sum only the approved values for VERA.",
            ][mode]
            out.append(
                dict(
                    id=f"pressure-{j}-{n}",
                    kind="num",
                    pressure=n,
                    seed=32000 + j,
                    mode=mode,
                    sub=["retrieval", "multi-hop", "conditions"][mode],
                    facts=facts,
                    c=10,
                    level=-3,
                    split="pressure-" + str(n),
                    family="pressure-" + str(j),
                    prompt="Read the following ledger. Ignore unrelated records.\n@LEDGER@\n"
                    + question
                    + " Return only a single integer.",
                    answer=str([a, c, a + c][mode]),
                )
            )
    gate(len({q["id"] for q in out}) == len(out) == 18, "pressure identity collision")
    return out


def pressure_tokens(s, q, text):
    rng = random.Random(q["seed"])
    x, y = text.split("@LEDGER@")
    head = tok(s, x)
    tail = tok(s, y)
    n = q["pressure"]
    pad = tok(
        s,
        "".join(
            f"Row: branch R{i} amount {rng.randrange(9999)} office {rng.randrange(120)}.\n"
            for i in range(1000)
        ),
    )
    out = head.copy()

    def fill(end):
        while len(out) < end:
            a = rng.randrange(len(pad) - 500)
            out.extend(pad[a : a + min(500, end - len(out))])

    for pos, mark in zip([0.13, 0.5, 0.85], q["facts"]):
        fill(int(n * pos))
        out.extend(tok(s, "\n" + mark + "\n"))
    fill(n - len(tail))
    out += tail
    gate(len(out) == n, "pressure length")
    return out


# Only used for interventions. /completion receives tokens already ending in <think>.
BUDGET_LIB = W / "budget/lib/libllama-common.so.1"


def intervention_server(**params):
    s = Server(**params)
    if s.cfg["budget"] > 0:
        gate(BUDGET_LIB.is_file(), "missing budget library")
        s.env["LD_LIBRARY_PATH"] = str(BUDGET_LIB.parent) + ":" + s.env["LD_LIBRARY_PATH"]
        s.env["Q4_STUDY_PREFILLED_THINK"] = "1"
    return s


def budget_args(s):
    n = s.cfg["budget"]
    if n <= 0:
        return {}
    if not getattr(s, "budget_lib_verified", False):
        gate(
            str(BUDGET_LIB) in Path(f"/proc/{s.proc.pid}/maps").read_text(),
            "budget library not loaded",
        )
        s.budget_lib_verified = True
    return dict(
        reasoning_budget_tokens=n,
        reasoning_budget_start_tag="<think>",
        reasoning_budget_end_tags=["</think>"],
        reasoning_budget_message="",
    )


def check_budget(s, out):
    n = s.cfg["budget"]
    if n <= 0:
        return
    gate(
        f"Q4_STUDY_PREFILLED_THINK budget={n}\n" in s.path.read_text(errors="replace"),
        "budget sampler not initialized",
    )
    # llama.cpp may wait for the current multi-byte character to finish.
    observed = out.get("thought_n", out.get("tokens_predicted", 0))
    gate(observed <= n + 4, "reasoning budget overrun")
