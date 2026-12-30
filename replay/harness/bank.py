"""Reconstruct the published splits. The original validation split is no longer blind."""

from core import *
import pyarrow.parquet as pq, csv, gzip, collections, ast, itertools, string, math
from judge5 import number

seed = 20261226
rng = random.Random(seed)
from pool import prior, available

old = Z
letter = string.ascii_uppercase


def lines(p):
    return list(map(json.loads, p.read_text().splitlines()))


def shuffled(a):
    a = list(a)
    rng.shuffle(a)
    return a


def load(f):
    return pq.read_table(f).to_pylist()


def norm(s):
    return re.sub(r"\W+", "", s.casefold())


seen = {norm(q["prompt"]) for q in prior}


def item(src, key, sub, txt, ans, kind="exact", **kw):
    return dict(
        source=src,
        source_id=str(key),
        sub=sub,
        prompt=txt,
        answer=ans,
        kind=kind,
        family=src + "-" + str(key),
        **kw,
    )


def choice(src, key, sub, p, opts, a, **kw):
    if not 2 <= len(opts) <= 26 or not 0 <= a < len(opts) or len(set(opts)) < len(opts):
        return
    if not p.strip() or re.search(
        r"下圖|如圖|下表|附圖|影像|image shown|figure below|diagram shown|<image>|picture below|following graph|refer to the figure",
        p,
        re.I,
    ):
        return
    if any(not v.strip() for v in opts):
        return
    if len(p) > 9000 or norm(p) in seen:
        return
    seen.add(norm(p))
    prompt = p.strip() + "\n" + "\n".join(letter[i] + ". " + y for i, y in enumerate(opts))
    prompt += (
        "\n只輸出代表正確選項的一個大寫英文字母。"
        if src.startswith("tw")
        else "\nReturn only the single uppercase option letter."
    )
    return item(src, key, sub, prompt, letter[a], "choice", **kw)


def sizes(split, c):
    if split == "main":
        return [40, 30, 20, 10]
    if split == "sealed":
        return [8, 6, 4, 2]
    if split == "cal":
        return [4, 3, 2, 1]
    if split == "confirm":
        return [110, 0, 0, 0]
    return {
        1: [6, 10, 14, 10],
        3: [6, 10, 14, 10],
        4: [4, 8, 12, 6],
        5: [3, 6, 7, 4],
        9: [3, 6, 7, 4],
        6: [3, 2, 1, 0],
        7: [3, 2, 1, 0],
        8: [3, 2, 1, 0],
        10: [3, 2, 1, 0],
        2: [3, 2, 1, 0],
    }[c]


splits = ["sealed", "think", "cal", "main", "confirm"]
tasks = [
    (sp, c, l, i)
    for sp in splits
    for c in range(1, 11)
    for l, n in enumerate(sizes(sp, c))
    for i in range(n)
]


def complexity_pool(items, metric):
    # Lower-cost sources feed basics. Choose from a band, not just the shortest.
    a = sorted(items, key=metric)

    def take(level):
        assert a, "source pool depleted"
        frac = [0.12, 0.46, 0.72, 0.91][level] + rng.uniform(-0.08, 0.08)
        return a.pop(min(len(a) - 1, int(frac * len(a))))

    return take


def setup_code():
    global code
    # Two exclusions were decided by isolated reference checks in the original run.
    items = sorted(
        (q for q in available() if q["id"] not in ("he-32", "mb-255")),
        key=lambda q: q["id"] + ".json.gz",
    )
    assert len(items) == 446, len(items)
    code = complexity_pool(shuffled(items), lambda x: x["cost"])


def coding(c, l):
    x = code(l)
    p = x["prompt"]
    fn = x["fn"]
    sub = (
        "函式實作"
        if x["cost"] < 50
        else ("資料結構" if re.search(r"list|dict|array|set|tuple|string", p, re.I) else "演算法")
    )
    if c == 2:
        # A parseable, deterministic mutant, wrong for at least one hidden test.
        tree = ast.parse(x["ref"])
        f = next(a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name == fn)
        for node in ast.walk(f):
            if isinstance(node, ast.Return) and node.value is not None:
                node.value = ast.Constant(None)
                break
        else:
            f.body.insert(0, ast.Return(ast.Constant(None)))
        mutant = ast.unparse(tree)
        if ast.dump(tree) == ast.dump(ast.parse(x["ref"])):
            f.body.insert(0, ast.Return(ast.Constant(None)))
            mutant = ast.unparse(tree)
        p += (
            "\nRepair the following incomplete or buggy implementation, including edge cases:\n"
            + mutant
        )
        sub = "修復與邊界"
    return item(
        x["source"],
        x["id"],
        sub,
        "Solve in Python 3.12. Output only the complete corrected implementation with all imports, no tests or console I/O. Required function: "
        + fn
        + "\n"
        + p,
        "tests",
        "code",
        test=x["test"],
        complexity=x["cost"],
        fn=fn,
        ref=x["ref"],
    )


def setup_mc():
    global pools, gs, logic, tw
    pools = collections.defaultdict(list)
    for name in ("all", "pro"):
        for i, x in enumerate(shuffled(load(Z / name))):
            subj = x.get("category", x.get("subject"))
            if subj not in (
                "physics",
                "chemistry",
                "biology",
                "history",
                "engineering",
                "economics",
                "business",
                "philosophy",
                "math",
                "psychology",
                "high_school_physics",
                "high_school_chemistry",
                "high_school_biology",
                "conceptual_physics",
                "elementary_mathematics",
                "electrical_engineering",
                "marketing",
                "high_school_microeconomics",
                "high_school_world_history",
                "sociology",
                "management",
                "formal_logic",
                "logical_fallacies",
                "high_school_statistics",
                "high_school_mathematics",
                "college_mathematics",
                "college_chemistry",
                "college_physics",
                "college_biology",
                "high_school_macroeconomics",
                "high_school_geography",
                "abstract_algebra",
            ):
                continue
            txt = x["question"]
            opts = x.get("choices", x.get("options"))
            if any(
                w in txt.lower()
                for w in (
                    "pathogen",
                    "viral vector",
                    "enrich uranium",
                    "engineer a virus",
                    "transform bacteria",
                    "plasmid",
                    "penetration test",
                    "exploit code",
                    "encryption",
                    "rsa key",
                )
            ):
                continue
            q = choice(
                name, digest(txt.encode())[:18], subj, txt, opts, x.get("answer_index", x["answer"])
            )
            if q:
                pools[subj].append(q)
    pools = {s: complexity_pool(a, lambda x: len(x["prompt"])) for s, a in pools.items()}
    prev = {q["id"] for q in prior}
    gs = []
    for x in shuffled(load(old / "gs")):
        a = x["answer"].split("####")[-1].strip().replace(",", "")
        k = "gs-" + digest(x["question"].encode())[:14]
        if k in prev or number(a) is None:
            continue
        gs.append(
            item(
                "gs",
                k,
                "多步運算",
                x["question"] + "\nReturn only the final number without units.",
                a,
                "num",
                steps=x["answer"].count("<<"),
            )
        )
    gs = complexity_pool(gs, lambda x: x["steps"])
    logic = {}
    for name in "logical_deduction tracking_shuffled_objects formal_fallacies_syllogisms_negation temporal_sequences reasoning_about_colored_objects navigate date_understanding object_counting auto_debugging code_line_description logic_grid_puzzle".split():
        items = []
        for x in shuffled(load(Z / name)):
            scores = x["multiple_choice_scores"]
            if scores.count(1) == 1:
                q = choice(
                    name,
                    str(x["idx"]) + "-" + digest(x["inputs"].encode())[:14],
                    name,
                    x["inputs"],
                    x["multiple_choice_targets"],
                    scores.index(1),
                )
            elif not scores and len(x["targets"]) == 1:
                q = item(
                    name,
                    x["idx"],
                    name,
                    x["inputs"] + "\nReturn only the requested value.",
                    x["targets"][0],
                )
            else:
                continue
            if q:
                items.append(q)
        logic[name] = complexity_pool(items, lambda q: len(q["prompt"]))
    tw = {}
    for name in "junior_chinese_exam tve_chinese_language chinese_language_and_literature geography_of_taiwan junior_social_studies ttqav2 jce_humanities official_document_management education".split():
        a = []
        for i, x in shuffled(enumerate(csv.DictReader(open(Z / name)))):
            if x["answer"] not in "ABCD":
                continue
            q = choice(
                "tw-" + name,
                i,
                name,
                x["question"],
                [x[k] for k in "ABCD"],
                letter.index(x["answer"]),
            )
            if q:
                a.append(q)
        tw[name] = complexity_pool(a, lambda q: len(q["prompt"]))


def mc(sp, c, l, i):
    val = sp == "sealed"

    def pick(which, names):
        a = names.split()
        return which[a[i % len(a)]](l)

    if c == 3:
        if val:
            return pick(
                pools,
                "high_school_statistics college_mathematics abstract_algebra high_school_mathematics",
            )
        if l <= 1 and i % 2 == 0:
            return gs(l)
        return pick(pools, "elementary_mathematics" if not l else "math")
    if c == 4:
        if val:
            return pick(pools, "formal_logic logical_fallacies")
        if not l:
            return pick(logic, "navigate date_understanding reasoning_about_colored_objects")
        return pick(
            logic,
            [
                "",
                "temporal_sequences tracking_shuffled_objects logical_deduction",
                "formal_fallacies_syllogisms_negation logical_deduction tracking_shuffled_objects",
                "logic_grid_puzzle logical_deduction",
            ][l],
        )
    if c == 5:
        return pick(
            pools,
            "college_biology college_chemistry college_physics"
            if val
            else (
                "high_school_biology high_school_chemistry conceptual_physics high_school_physics"
                if not l
                else "biology chemistry physics"
            ),
        )
    if c == 6:
        return pick(
            pools,
            "high_school_macroeconomics high_school_geography management"
            if val
            else (
                "electrical_engineering marketing high_school_world_history sociology high_school_microeconomics"
                if not l
                else "engineering business economics philosophy history psychology"
            ),
        )
    if c == 7:
        return pick(
            tw,
            "education jce_humanities official_document_management"
            if val
            else (
                "junior_chinese_exam junior_social_studies ttqav2 geography_of_taiwan"
                if not l
                else "tve_chinese_language geography_of_taiwan chinese_language_and_literature"
            ),
        )


def trace(sp, l, i):
    r = rng
    a = r.sample(range(-40, 51), 4 + 2 * l + i % 4)
    n, m = r.sample(range(2, 9), 2)
    original = a.copy()
    state = 0
    lines = []
    if sp == "sealed":
        b = []
        for x in a:
            if x % n:
                b.insert(0, x)
            elif b:
                b.pop()
        prog = f"b=[]\nfor x in {a}:\n    if x%{n}: b.insert(0,x)\n    elif b: b.pop()\nprint(b[{i % 3}::2])"
        state = b[i % 3 :: 2]
    else:
        for j in range(1 + 2 * l + i % 3):
            op = r.choice(
                [
                    "drop",
                    "map",
                    "diff",
                    "reverse",
                    "sort",
                    "rotate",
                    "filter",
                    "append",
                    "slice",
                    "unique",
                ]
            )
            if op == "drop":
                a = a[1:]
                line = "a=a[1:]"
            if op == "map":
                a = [(x * n + j) % m for x in a]
                line = f"a=[(x*{n}+{j})%{m} for x in a]"
            if op == "diff":
                a = [y - x for x, y in zip(a, a[1:])]
                line = "a=[y-x for x,y in zip(a,a[1:])]"
            if op == "reverse":
                a.reverse()
                line = "a.reverse()"
            if op == "sort":
                a.sort(key=abs)
                line = "a.sort(key=abs)"
            if op == "rotate":
                a = a[n:] + a[:n]
                line = f"a=a[{n}:]+a[:{n}]"
            if op == "filter":
                a = [x for x in a if x % m]
                line = f"a=[x for x in a if x%{m}]"
            if op == "append":
                a.append(sum(a) % n)
                line = f"a.append(sum(a)%{n})"
            if op == "slice":
                a = a[::-2]
                line = "a=a[::-2]"
            if op == "unique":
                a = list(dict.fromkeys(a))
                line = "a=list(dict.fromkeys(a))"
            lines.append(line)
        prog = "a=" + str(original) + "\n" + "\n".join(lines) + "\nprint(a)"
        state = a
    return item(
        "local-trace",
        digest(prog.encode())[:20],
        "執行追蹤",
        "What exactly does this Python 3 program print? Return only the JSON array.\n" + prog,
        state,
        "json",
        program=prog,
    )


def setup_agent():
    global agents
    used = {q.get("func") for q in prior}
    agents = {}
    for name, answers in [("bf", "ans"), ("live", "liveans")]:
        keys = {x["id"]: x["ground_truth"] for x in lines(old / answers)}
        a = []
        for x in shuffled(lines(old / name)):
            if len(x["function"]) != 1 or len(x["question"]) != 1 or len(x["question"][0]) != 1:
                continue
            f = x["function"][0]
            fn = f["name"]
            expect = keys.get(x["id"])
            if fn in used or not expect or len(expect) != 1 or fn not in expect[0]:
                continue
            arg = expect[0][fn]
            if not all(
                isinstance(l, list) and l and all(isinstance(y, (int, float, str, bool)) for y in l)
                for l in arg.values()
            ):
                continue
            if any(k not in arg for k in f["parameters"].get("required", [])):
                continue
            content = x["question"][0][0]["content"]
            if norm(content) in seen or re.search(
                "password|exploit|weapon|virus|cipher|malware|genome", content, re.I
            ):
                continue
            used.add(fn)
            seen.add(norm(content))
            a.append((x["id"], f, content, arg))
        print("agent", name, len(a))
        agents[name] = complexity_pool(a, lambda x: len(x[3]))


def agent(sp, l, i):
    name = "live" if sp == "sealed" else "bf"
    key, f, txt, ans = agents[name](l)
    mode = ["call", "lookup", "retry", "recover"][l]
    if not l and i % 8 == 5:
        mode = "missing"
    base = 'Use only the simulated tools described below. Output exactly one JSON object per turn, no prose. Never execute external actions. For a call use {"name":tool_name,"arguments":{...}}. Omit unspecified optional arguments. If the actual request is absent, output {"missing":"request"} and do not call a tool.\n'
    fn = f["name"]
    if mode == "missing":
        txt = "[request absent]"
    if l > 0:
        base += 'First call discover with {"query":"schema"} for the tool schema. Then call that tool. If temporarily unavailable, retry the same call once. If the schema is stale, call refresh with the error ticket as {"ticket":ticket}, then use the new name. After success return exactly {"receipt":value} with the receipt from the tool.\n'
    else:
        base += (
            "Return the requested call directly. Available tools: "
            + json.dumps(
                [
                    f,
                    dict(
                        name="show_help",
                        description="Describe the interface without performing the requested calculation.",
                        parameters={},
                    ),
                ],
                ensure_ascii=False,
            )
            + "\n"
        )
    return item(name, key, mode, base + "Request: " + txt, ans, "agent", fn=fn, schema=f, mode=mode)


def instructions(sp, l, i):
    r = rng
    words = r.sample(
        "蘋果 藍莓 松柏 蘭花 春天 夏天 袋鼠 斑馬 海豚 楊桃 浪花 木瓜 黃瓜 楓葉 榕樹 山坡 銀杏 芒果 茶葉 香蕉 灰熊 西瓜 紫藤 河馬 荔枝 梨子 木棉 芋頭 鳳梨 獅子 野薑 鯨魚 清水 北風".split(),
        9 + l * 2,
    )
    rules = []
    orig = words.copy()
    for j in range(l + 1 + i % 2):
        op = r.choice(
            (
                ["even", "last", "move", "swap"]
                if sp == "sealed"
                else ["reverse", "first", "take", "skip", "append", "prepend", "drop", "rotate"]
            )
        )
        n = r.randint(1, max(1, len(words) // 2))
        if op == "reverse":
            words = words[::-1]
            t = "顛倒順序"
        if op == "first":
            words = words[: n + 1]
            t = f"只保留前 {n + 1} 項"
        if op == "take":
            words = words[::2]
            t = "只保留第 1、3、5 等奇數位置"
        if op == "skip":
            words = words[n:]
            t = f"去掉最前面 {n} 項"
        if op == "drop":
            w = r.choice(words)
            words.remove(w)
            t = f"刪除第一個「{w}」"
        if op == "rotate":
            words = words[n:] + words[:n]
            t = f"將前 {n} 項依原順序移到尾端"
        if op == "append":
            words.append(words[0])
            t = "把第一項複製到最後"
        if op == "prepend":
            words.insert(0, words[-1])
            t = "把最後一項複製到最前"
        if op == "even":
            words = words[1::2]
            t = "只取偶數位置"
        if op == "last":
            words = words[-n:]
            t = f"只留最後 {n} 項"
        if op == "move":
            words = words[-n:] + words[:-n]
            t = f"將末 {n} 項整段移到開頭"
        if op == "swap":
            words[-1], words[0] = words[0], words[-1]
            t = "交換第一與最後一項"
        rules.append(t)
        if len(words) <= 2:
            break
    p = (
        "從 1 開始編號，逐步處理清單，每步完成後重新編號。原始清單為 "
        + str(orig)
        + "。依序"
        + "，再".join(rules)
        + "。"
    )
    key = r.choice(["result", "名單", "items", "結果"])
    if i % 3 == 0:
        p += "只回傳合法 JSON 物件，以「" + key + "」為唯一鍵，值為處理後的字串陣列，不加程式碼框。"
        ans = {key: words}
        kind = "strictjson"
    elif i % 3 == 1:
        sep = r.choice([" / ", "|", "、", " → "])
        p += f"用「{sep}」連接清單，保留分隔符中的空格。只輸出一行，前後加上半形方括號。"
        ans = "[" + sep.join(words) + "]"
        kind = "exact"
    else:
        p += "若最後長度為奇數則首行寫 ODD，否則首行寫 EVEN。接著每項各占一行，以「- 」開頭。不可有其他內容。"
        ans = ("ODD" if len(words) % 2 else "EVEN") + "".join("\n- " + w for w in words)
        kind = "exact"
    return item(
        "local-rules",
        digest(p.encode())[:18],
        ["結構", "複合", "條件"][i % 3],
        p,
        ans,
        kind,
        steps=rules,
    )


def table(sp, l, i):
    r = rng
    n = [10, 48, 160, 480][l]
    uids = r.sample(range(10000, 99999), n)
    locs = r.sample("宜蘭 板橋 淡水 斗六 左營 永康 竹北 北投 北港 太平 后里 澎湖".split(), 5)
    data = {u: (r.choice(locs), r.randrange(2, 90), r.randrange(1, 500)) for u in uids}
    name = r.choice(list(data.values()))[0]
    doc = ["編號,站點,件數,單價"] + [f"{u},{a},{b},{c}" for u, (a, b, c) in data.items()]
    subset = [u for u, (a, b, c) in data.items() if a == name]
    desc = "站點為" + name
    if i % 3 != 0 or l >= 2:
        mapping = dict(zip(locs, r.sample(["甲", "乙", "丙", "丁", "戊"], 5)))
        doc.append("附表 A 的站點分類 " + json.dumps(mapping, ensure_ascii=False))
        desc = "附表 A 中分類為" + mapping[name] + "的站點"
        if i % 3 == 2 or l >= 2:
            lookup = {
                f"K{r.randrange(1000000) + j * 1000000}": m for j, m in enumerate(mapping.values())
            }
            doc.append("附表 B 代碼對分類 " + json.dumps(lookup, ensure_ascii=False))
            desc = (
                "經附表 B 和 A 找出代碼 "
                + next(k for k, v in lookup.items() if v == mapping[name])
                + " 對應的站點"
            )
    if l >= 1:
        cut = r.choice([data[u][1] for u in subset])
        subset = [u for u in subset if data[u][1] >= cut]
        desc += f"且件數至少 {cut}"
    if l >= 2:
        omit = r.sample(subset, len(subset) // 3)
        subset = [u for u in subset if u not in omit]
        doc.insert(n // 2, "退貨編號 " + str(omit))
        desc += "，排除退貨"
    if sp == "sealed":
        desc += "，只採計單價最高的兩筆（同價先取編號小者，不足兩筆則全部）"
        subset = sorted(subset, key=lambda u: (-data[u][2], u))[:2]
    mode = r.choice(["件數", "單價", "金額（件數乘單價）"])

    def val(u):
        a, b, c = data[u]
        return {"件數": b, "單價": c, "金額（件數乘單價）": b * c}[mode]

    total = sum(map(val, subset))
    prompt = (
        "\n".join(doc)
        + f"\n條件為{desc}。求{mode}總和。只輸出 JSON 物件，total 為整數，ids 為所有採計編號的整數陣列，由小到大排序。"
    )
    return item(
        "local-doc",
        digest(prompt.encode())[:20],
        ["表格", "跨文件", "多跳"][i % 3],
        prompt,
        dict(total=total, ids=sorted(subset)),
        "json",
    )


def filter_task(sp, l, i):
    r = rng
    n = 5 + l * 3
    ids = r.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), n)
    dates = r.sample(range(1, 29), n)
    records = [
        dict(
            id=k,
            day=dates[j],
            status=r.choice(["open", "hold", "done"]),
            group=r.choice("PQR"),
            value=r.randrange(1, 50),
        )
        for j, k in enumerate(ids)
    ]
    conditions = []
    data = records.copy()
    for field in r.sample(["day", "value", "group", "status"], l + 1):
        x = r.choice(data)[field]
        if isinstance(x, int):
            op = r.choice([">=", "<="])
            conditions.append(f"{field} {op} {x}")
            data = [d for d in data if (d[field] >= x if op == ">=" else d[field] <= x)]
        else:
            conditions.append(f"{field} 等於 {x}")
            data = [d for d in data if d[field] == x]
    key = r.choice(["id", "day"])
    rev = r.choice([True, False])
    res = [x["id"] for x in sorted(data, key=lambda d: d[key], reverse=rev)]
    p = (
        "以下為案件紀錄。"
        + json.dumps(records)
        + "。只留下同時符合 "
        + " 且 ".join(conditions)
        + " 的案件，依 "
        + key
        + (" 遞減" if rev else " 遞增")
        + "排序。"
    )
    if sp == "sealed":
        p += "回傳 CSV，表頭固定 rank,id。從 1 排到最後，逗號兩側無空格，不加框線或說明。"
        a = "rank,id\n" + "\n".join(f"{j + 1},{x}" for j, x in enumerate(res))
        k = "exact"
    elif i % 3 == 1:
        p += "只回傳案件編號的 JSON 字串陣列，不加標題或程式碼框。"
        a = res
        k = "strictjson"
    else:
        p += "只回傳一行，以冒號連接所有符合的案件編號。若恰好一筆，改用小寫。"
        a = ":".join(res) if len(res) > 1 else res[0].lower()
        k = "exact"
    return item("local-cases", digest(p.encode())[:18], "條件篩選", p, a, k, steps=conditions)


def linked(sp, l, i):
    n = [8, 40, 120, 350][l]
    keys = rng.sample(range(100000, 999999), n)
    route = rng.sample(keys, n)
    records = {k: rng.choice("ABCDE") + str(rng.randrange(100, 999)) for k in keys}
    a = rng.choice(keys)
    hops = l + 1
    chain = [a]
    for _ in range(hops):
        a = route[(route.index(a) + 1) % n]
        chain.append(a)
    lines = [f"{k} -> {route[(route.index(k) + 1) % n]}" for k in keys]
    tags = [f"{k} : {records[k]}" for k in shuffled(keys)]
    if sp == "sealed":
        lines = [y + " <- " + x for x, y in (row.split(" -> ") for row in lines)]
    p = (
        "交接清單，每次沿箭頭方向移動一站。\n"
        + "\n".join(lines)
        + "\n站點標記表\n"
        + "\n".join(tags)
        + f"\n從 {chain[0]} 出發，移動 {hops} 次。只輸出 JSON 物件。path 為依序經過的所有站點編號（整數陣列，含起點），tag 為終點標記。"
    )
    return item(
        "local-linked",
        digest(p.encode())[:18],
        "跨文件路徑",
        p,
        dict(path=chain, tag=records[a]),
        "json",
    )


def arithmetic(l, i):
    from fractions import Fraction

    r = rng
    a, b, c = r.sample(range(3, 200), 3)
    expr, ans = r.choice(
        [
            (f"{a}+{b}", a + b),
            (f"{a}*{c}-{b}", a * c - b),
            (f"{a}*{b} + {b}*{c}", b * (a + c)),
            (f"{a * b}/{b} - {c}", a - c),
            (f"{a}x + {b} = {a * c + b}, 求 x", c),
            (f"求 {a} 與 {b} 的最大公因數", math.gcd(a, b)),
            (f"把 {a} 公尺和 {b} 公分相加，換成公分", 100 * a + b),
        ]
    )
    return item(
        "local-basic",
        digest(expr.encode())[:18],
        "基本運算",
        "計算 " + expr + "，只回覆最終整數。",
        str(ans),
        "num",
    )


def build():
    setup_code()
    setup_mc()
    setup_agent()
    catalog = {}
    hashes = {}
    index = []
    sources = {}
    from judge5 import verify_grading

    sources = json.loads((ROOT / "results/sources.json").read_text())
    buckets = collections.defaultdict(list)
    for sp, c, l, i in tasks:
        checktime()
        if c == 1:
            q = coding(c, l)
        elif c == 2:
            if l == 0 and i < 4 and sp in ("main", "cal", "think"):
                q = logic["auto_debugging" if i % 2 else "code_line_description"](l)
            elif i % 2 or (l >= 2 and i % 3):
                q = coding(c, l)
            else:
                q = trace(sp, l, i)
        elif c == 3 and l == 0 and i % 4 == 0 and sp != "sealed":
            q = arithmetic(l, i)
        elif c <= 7:
            q = mc(sp, c, l, i)
        elif c == 8:
            q = (filter_task if i % 2 else instructions)(sp, l, i)
        elif c == 9:
            q = agent(sp, l, i)
        else:
            q = (linked if i % 4 == 3 else table)(sp, l, i)
        uid = f"{sp}-{c:02d}-{l}-{i:03d}"
        ph = digest(norm(q["prompt"]).encode())
        if ph in hashes:
            raise ValueError((uid, "duplicate", hashes[ph]))
        hashes[ph] = uid
        q.update(
            id=uid,
            c=c,
            level=l,
            split=sp,
            seed=seed + len(catalog),
            prompt_sha=digest(q["prompt"].encode()),
            language="zh-Hant" if re.search("[一-龥]", q["prompt"]) else "en",
            basic=q["sub"] if l == 0 else None,
        )
        verify_grading(q)
        catalog[uid] = q
        buckets[sp, c, l].append(uid)
    for sp0, c, l0 in sorted(buckets):
        rng.shuffle(buckets[sp0, c, l0])
    schedule = {}
    for sp in splits:
        seq = []
        for l in range(4):
            n = max(sizes(sp, c)[l] for c in range(1, 11))
            for i in range(0, n, 2):
                ids = sum((buckets[sp, c, l][i : i + 2] for c in range(1, 11)), [])
                seq += shuffled(ids)
        schedule[sp] = seq
    assert list(map(len, schedule.values())) == [200, 180, 100, 1000, 1100]
    repeats = [
        uid
        for c in range(1, 11)
        for l, n in enumerate([4, 3, 2, 1])
        for uid in rng.sample(buckets["main", c, l], n)
    ]
    schedule["repeat"] = shuffled(repeats)
    for uid, q in catalog.items():
        src = q["source"].removeprefix("tw-")
        assert src in sources or src.startswith("local"), src
        index.append(
            {
                k: q[k]
                for k in (
                    "id",
                    "split",
                    "c",
                    "level",
                    "source",
                    "source_id",
                    "sub",
                    "language",
                    "prompt_sha",
                    "family",
                    "kind",
                    "seed",
                    "basic",
                )
            }
        )
    assert len(set(x["family"] for x in index)) == len(catalog)
    assert not set(x["prompt_sha"] for x in index) & set(x["prompt_sha"] for x in prior)
    # Recreate the frozen exception by prepending a return to the reference. No execution of benchmark code during reconstruction.
    for uid in json.loads(CFG_LOCK.read_text())["stronger_mutants"]:
        q = catalog[uid]
        head, mutant = q["prompt"].split("including edge cases:\n", 1)
        tree = ast.parse(q["ref"])
        fun = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == q["fn"])
        fun.body.insert(0, ast.Return(ast.Constant(None)))
        q["prompt"] = head + "including edge cases:\n" + ast.unparse(tree)
        q["prompt_sha"] = digest(q["prompt"].encode())
    data = {sp: {k: catalog[k] for k in schedule[sp]} for sp in splits}
    return data, schedule["repeat"]
