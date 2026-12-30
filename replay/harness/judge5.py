"""No local execution of model output. Each code answer uses a fresh sandbox."""

from core import *
from decimal import Decimal


def isolated(source, limit=12):
    image = os.environ["Q4_JUDGE_ID"]
    gate(re.fullmatch("sha256:[a-f0-9]{64}", image), "image")
    name = "q4r3judge-" + secrets.token_hex(8)
    nonce = secrets.token_hex(16)
    args = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt=no-new-privileges",
        "--memory",
        "512m",
        "--memory-swap",
        "512m",
        "--cpus",
        "1",
        "--pids-limit",
        "32",
        "--ulimit",
        "nofile=64:64",
        "--ulimit",
        "core=0",
        "--log-driver",
        "none",
        image,
        "timeout",
        "-k",
        "1",
        str(limit),
        "python",
        "-IB",
        "-c",
        """import sys,os,json
src,token=json.load(sys.stdin)
with open(os.devnull,'w') as dev:
 out=os.dup(1)
 os.dup2(dev.fileno(),1)
 os.dup2(dev.fileno(),2)
 exec(compile(src,'task','exec'),{'__name__':'__main__'})
 os.write(out,token.encode())""",
    ]
    checktime()
    p = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.DEVNULL)

    def send():
        try:
            p.stdin.write(json.dumps([source, nonce]).encode())
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    writer = threading.Thread(target=send, daemon=True)
    writer.start()
    try:
        t0 = time.monotonic()
        while p.poll() is None:
            checktime()
            if time.monotonic() - t0 > limit + 10:
                raise Failed("container stalled")
            time.sleep(0.1)
        rc = p.returncode
        output = p.stdout.read(100)
        if rc in (125, 126, 127):
            raise Failed("docker unavailable " + str(rc))
        return (rc == 0 and output == nonce.encode()), rc
    finally:
        if p.poll() is None:
            sp.run(["docker", "kill", name], timeout=6, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            terminate(p)
        p.stdout.close()


def unbox(answer):
    x = answer.strip()
    m = re.findall(r"\\boxed\{([^{}]+)\}", x)
    if m:
        return m[-1].strip()
    return x.splitlines()[-1].strip().strip(".*$ ") if x else ""


def number(x):
    x = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$|,))", "", x)
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", x):
        return None
    return Decimal(x)


def fenced(s):
    blocks = re.findall(r"\x60{3}(?:python3?|json)?[ \t]*\n(.*?)\x60{3}", s, re.S | re.I)
    return blocks[-1].strip() if blocks else s.strip()


def same(a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def grade(q, out):
    src = fenced(out)
    if not src or len(src) > 120000:
        return False, "invalid_code"
    ok, rc = isolated(src + "\n\n" + q["test"])
    return ok, "test_exit_" + str(rc)


def equal(a, b):
    if isinstance(b, dict):
        return (
            isinstance(a, dict) and set(a) == set(b) and all(equal(a[k], v) for k, v in b.items())
        )
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return same(a, b)


def strict(s):
    def pairs(a):
        if len(a) != len(dict(a)):
            raise ValueError("duplicate keys")
        return dict(a)

    return json.loads(s, object_pairs_hook=pairs)


def evaluate(q, out):
    if not out.strip():
        return False, "empty"
    t = q["kind"]
    ref = q["answer"]
    if t == "code":
        return grade(dict(kind="he", test=q["test"]), out)
    if t == "num":
        return number(unbox(out)) == number(str(ref)) and number(str(ref)) is not None, "numeric"
    if t in ["json", "strictjson"]:
        try:
            got = strict(out if t == "strictjson" else fenced(out))
            return equal(got, ref), {k: equal(got.get(k), v) for k, v in ref.items()} if isinstance(
                got, dict
            ) and isinstance(ref, dict) else "json"
        except (TypeError, ValueError, RecursionError):
            return False, "invalid_json"
    if t == "choice":
        return out.strip() == ref, "single_letter"
    if t == "exact":
        return out.strip() == ref, dict(
            type="exact",
            line_match=[x == y for x, y in zip(out.strip().splitlines(), str(ref).splitlines())],
            line_count=len(out.strip().splitlines()),
        )
    raise Failed(t)


def agent_step(q, state, out):
    try:
        x = strict(out)
    except (ValueError, RecursionError):
        return "wrong", "invalid_json"
    if not isinstance(x, dict):
        return "wrong", "type"
    mode = q["mode"]
    if mode == "missing":
        return ("done" if x == {"missing": "request"} else "wrong"), "clarification"
    if state == "receipt":
        return ("done" if x == {"receipt": q["id"] + "-ok"} else "wrong"), "receipt"
    if set(x) != {"name", "arguments"} or not isinstance(x["arguments"], dict):
        return "wrong", "schema"
    fn = x["name"]
    a = x["arguments"]
    if state == "start" and mode != "call":
        if fn != "discover" or a != {"query": "schema"}:
            return "wrong", "discovery"
        return "apply", q["schema"]
    if state == "refresh":
        if fn != "refresh" or a != {"ticket": q["id"]}:
            return "wrong", "refresh"
        return "new", dict(name=q["fn"] + "_v2")
    if fn != q["fn"] + ("_v2" if state == "new" else ""):
        return "wrong", "wrong_function"
    e = q["answer"]
    if not (
        set(q["schema"]["parameters"].get("required", [])) <= a.keys() <= e.keys()
        and all(any(same(a.get(k, ""), v) for v in vs) for k, vs in e.items())
    ):
        return "wrong", "arguments"
    if mode == "call":
        return "done", "direct"
    if state == "apply" and mode == "retry":
        return "retry", dict(error="temporarily unavailable")
    if state == "apply" and mode == "recover":
        return "refresh", dict(error="schema stale", ticket=q["id"])
    return "receipt", dict(receipt=q["id"] + "-ok")


def verify_grading(q):
    t = q["kind"]
    if t == "agent":
        a = {k: vs[0] for k, vs in q["answer"].items()}
        action = dict(name=q["fn"], arguments=a)
        if q["mode"] == "missing":
            path = [dict(missing="request")]
        elif q["mode"] == "call":
            path = [action]
        else:
            path = [dict(name="discover", arguments=dict(query="schema")), action]
            if q["mode"] == "retry":
                path += [action]
            if q["mode"] == "recover":
                path += [
                    dict(name="refresh", arguments=dict(ticket=q["id"])),
                    dict(action, name=q["fn"] + "_v2"),
                ]
            path.append(dict(receipt=q["id"] + "-ok"))
        state = "start"
        for msg in path:
            assert (
                agent_step(q, state, "{")[0] == "wrong" and agent_step(q, state, "{}")[0] == "wrong"
            )
            state, _ = agent_step(q, state, json.dumps(msg))
        assert state == "done", q["id"]
    elif t != "code":
        a = json.dumps(q["answer"]) if t in ("json", "strictjson") else str(q["answer"])
        assert evaluate(q, a)[0] and not evaluate(q, "")[0] and not evaluate(q, "bad-format!")[0], (
            q["id"]
        )
        if t == "strictjson":
            assert not evaluate(q, "~~~" + a)[0]
