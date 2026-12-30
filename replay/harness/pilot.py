from core import *
from judge5 import number
import pyarrow.parquet as pq
import random, itertools, math, collections

seed = 20261225
rng = random.Random(seed)
seen = []
funcs = set()


def unique(s):
    s = re.sub(r"\d+", "N", re.sub(r"\s+", " ", s.lower()))
    seq = set(s[i : i + 6] for i in range(len(s) - 5))
    if any(len(t & seq) / max(1, len(t | seq)) > 0.50 for t in seen):
        return False
    seen.append(seq)
    return True


def pool(name):
    items = pq.read_table(Z / name).to_pylist()
    rng.shuffle(items)
    for j, x in enumerate(items):
        if name == "gs":
            q = x["question"]
            ans = x["answer"].split("####")[-1].strip().replace(",", "")
            if number(ans) is not None and unique(q):
                yield dict(
                    kind=name,
                    id="gs-" + digest(q.encode())[:14],
                    prompt=q + "\nReturn only the final number without units.",
                    answer=ans,
                )
            continue
        if j == 0:
            continue
        task = x["task_id"]
        if name == "he":
            prompt = x["prompt"]
            fn = x["entry_point"]
            ref = prompt + x["canonical_solution"]
            test = x["test"] + "\ncheck(" + fn + ")\n"
        else:
            prompt = x["prompt"] + "\nExamples:\n" + "\n".join(x["test_list"][:3])
            ref = "\n".join(x.get("test_imports") or []) + "\n" + x["code"]
            fn = (
                re.findall(r"def\s+(\w+)\(", x["code"])[0]
                if re.search(r"def\s+(\w+)\(", x["code"])
                else ""
            )
            if not fn or ("def " + fn + "(") not in ref:
                continue
            test = x["test"]
        if fn in funcs or not unique(x["prompt"]):
            continue
        q = dict(
            kind=name,
            id=name + "-" + str(task).split("/")[-1],
            prompt="Solve in Python 3.12. Output only a complete Python implementation with all imports and the requested function. No tests or console I/O.\n"
            + prompt,
            test=test,
        )
        funcs.add(fn)
        yield q


def bf(live):
    ans = {
        x["id"]: x["ground_truth"]
        for x in map(json.loads, (Z / ("liveans" if live else "ans")).read_text().splitlines())
    }
    items = list(map(json.loads, (Z / ("live" if live else "bf")).read_text().splitlines()))
    rng.shuffle(items)
    for x in items:
        if len(x["function"]) != 1 or len(x["question"]) != 1 or len(x["question"][0]) != 1:
            continue
        f = x["function"][0]
        fn = f["name"]
        a = ans.get(x["id"])
        if not a or len(a) != 1 or fn not in a[0] or fn in funcs:
            continue
        args = a[0][fn]
        if not all(
            isinstance(v, list) and v and all(isinstance(y, (int, float, str, bool)) for y in v)
            for v in args.values()
        ):
            continue
        content = x["question"][0][0]["content"]
        if not unique(content):
            continue
        funcs.add(fn)
        prompt = (
            'Return one JSON object with keys "name" and "arguments". Do not execute anything. Use the provided function schema. Omit unspecified optional arguments.\n'
            + json.dumps(f, ensure_ascii=False)
            + "\nRequest: "
            + content
        )
        yield dict(kind="bf", id=x["id"], func=fn, answer=args, prompt=prompt)


def custom(kind, split, j):
    # Holdout uses entirely separate template families.
    r = random.Random(seed + {"zh": 100, "math": 300}[kind] + 1000 * split + j)
    a, b, c = r.sample(range(4, 15), 3)
    if kind == "zh":
        v = [r.randrange(10, 140) for _ in range(13)]
        if split == 2:
            if j % 2:
                prompt = f"某月每天的到貨箱數依次為 {v}。連續 {a // 3 + 2} 天的到貨總量最大是多少？"
                ans = max(sum(v[i : i + a // 3 + 2]) for i in range(14 - a // 3 - 2))
            else:
                prompt = f"機器依序讀取 {v}。計數器從 {a} 開始，每讀奇數就加上該數，讀偶數就將當前計數器除以二並向下取整。最後計數器是多少？"
                ans = a
                for x in v:
                    ans = ans + x if x % 2 else ans // 2
        elif j % 2:
            prompt = f"訂單金額為 {v}。只處理大於 {3 * a} 元且未達 {9 * b} 元的訂單，每張收取 {c} 元手續費後餘款合計多少？若沒有符合的訂單則為零。"
            ans = sum(x - c for x in v if 3 * a < x < 9 * b)
        else:
            prompt = f"班次人數為 {v}。每班各自分車，每車至多坐 {a} 人，不能跨班共乘，總共至少需要多少車次？"
            ans = sum((x + a - 1) // a for x in v)
    elif split == 2:
        if j % 2:
            n = 24 + a
            t = 3 + b % 4
            prompt = f"有 {n} 個編號座位圍成一圈，任選 {t} 個座位，任兩個選到的座位都不能相鄰。旋轉後座號不同便算不同。求選法數。"
            ans = math.comb(n - t, t) + math.comb(n - t - 1, t - 1)
        else:
            n = 25 + a
            prompt = f"將 {n} 個相同球分到五個不同箱，每個箱子至少一球且至多 {b + 4} 球。求分法數。"
            ans = sum(
                1 for w in itertools.product(range(1, b + 5), repeat=4) if 1 <= n - sum(w) <= b + 4
            )
    elif j % 2:
        n = 10 + a
        m = 3 + b % 4
        prompt = f"將 {n} 個不同物品分給 {m} 個不同的人，每人至少一件。求分法數。"
        ans = sum((-1) ** i * math.comb(m, i) * (m - i) ** n for i in range(m + 1))
    else:
        n = a + b + 10
        prompt = f"從座標 (0,0) 每次往右或往上走一步，到 ({n},{n})。不得經過 ({a},{b}) 或 ({a + c},{b + c})。求路徑條數。"
        paths = lambda x, y: math.comb(x + y, x)
        ans = (
            paths(n, n)
            - paths(a, b) * paths(n - a, n - b)
            - paths(a + c, b + c) * paths(n - a - c, n - b - c)
            + paths(a, b) * paths(c, c) * paths(n - a - c, n - b - c)
        )
    return dict(
        kind=kind,
        id=f"{kind}-{split}-{j}",
        prompt=prompt + "只輸出最終整數，不加千位符號或單位。",
        answer=str(ans),
    )


def build():
    # Replay frozen pilot selection. There were no excluded pilot solutions.
    all_items = []
    pools = {k: pool(k) for k in ("he", "mb", "gs")}
    pools["bf"] = bf(False)
    ids = set()
    prompts = set()
    manifest = []
    for split, counts in enumerate(
        [(8, 6, 6, 6, 6, 8), (12, 20, 20, 8, 10, 10), (10, 14, 14, 6, 8, 8)]
    ):
        if split == 2:
            pools["bf"] = bf(True)
        rr = []
        for kind, count in zip(("he", "mb", "gs", "math", "bf", "zh"), counts):
            print(now(), split, kind, count, flush=True)
            j = 0
            for _ in range(count):
                while True:
                    q = next(pools[kind]) if kind in pools else custom(kind, split, j)
                    j += 1
                    if q["prompt"] not in prompts:
                        break
                gate(q["id"] not in ids, "duplicate ID")
                ids.add(q["id"])
                prompts.add(q["prompt"])
                rr.append(q)
        # Round-robin stratified blocks.
        groups = collections.defaultdict(list)
        for q in rr:
            groups[q["kind"]].append(q)
        blocks = [[] for _ in range(len(rr) // 10)]
        i = 0
        for group in groups.values():
            for q in group:
                blocks[i % len(blocks)].append(q)
                i += 1
        for b in blocks:
            rng.shuffle(b)
            gate(len(b) == 10, "block")
        name = ["screen", "semi", "holdout"][split]
        data = sum(blocks, [])
        for i, q in enumerate(data):
            q["seed"] = seed + split * 1000 + i
            q["prompt_sha"] = digest(q["prompt"].encode())
        all_items.extend(data)
    assert len(all_items) == 180
    return all_items
