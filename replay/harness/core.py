"""Local single-slot research server, isolated from platform services."""

import random
from pathlib import Path
import os, time, sys, json, hashlib, signal, subprocess as sp, threading, fcntl, tomllib, secrets, re, datetime, shutil, socket, contextlib, http.client
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Taipei")


def now():
    return datetime.datetime.now(TZ).isoformat(timespec="seconds")


E = Path(__file__).resolve().parent
if sys.version_info[:2] != (3, 12) or not __debug__:
    raise SystemExit("Use CPython 3.12 with assertions enabled")
os.umask(0o077)
ROOT = E.parents[1]
WORK = Path(os.environ["Q4_WORK"]).expanduser().resolve()
if not os.path.isabs(os.environ["Q4_WORK"]) or WORK.is_relative_to(ROOT):
    raise SystemExit("Choose a private Q4_WORK outside the checkout")
WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
if WORK.stat().st_uid != os.getuid() or WORK.stat().st_mode & 0o077:
    raise SystemExit("Q4_WORK must be private (owner only)")
D = WORK / "run"
Z = WORK / "bank"
W = WORK / "engine"
BASE = W / "fixed"
B = WORK / "b13683"
X = B / "llama-b13683/llama-server"
MODEL = WORK / "model" / json.loads((ROOT / "results/weights.json").read_text())[0]["filename"]
I = "replay"
CFG_LOCK = E.parent / "recipe.json"
KSET = (8, 10, 12, 16, 20, 24)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(name, data):
    p = D / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(
            data
            if isinstance(data, str)
            else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        )
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    fd = os.open(p.parent, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def append(name, d):
    with open(D / name, "a") as f:
        f.write(json.dumps(dict(d, at=now()), ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read(name):
    return json.loads((D / name).read_text())


def rows(name):
    return (
        [json.loads(s) for s in (D / name).read_text().splitlines()] if (D / name).exists() else []
    )


def status(stage, **data):
    global updated
    dump(
        "status.md",
        f"# Qwen4 v0.5r3 · {stage}\n\n{now()}\n\n"
        + "".join(f"- {k}　{v}\n" for k, v in data.items()),
    )
    print(now(), stage, data, flush=True)
    updated = time.monotonic()


class Stop(Exception):
    pass


class Limit(Stop):
    pass


class Failed(Exception):
    pass


def gate(c, msg):
    if not c:
        raise Failed(msg)


def gpu():
    a = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,temperature.gpu,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        timeout=6,
        text=True,
    ).strip()
    mem = dict(s.split(":", 1) for s in Path("/proc/meminfo").read_text().splitlines())
    vm = dict(s.split() for s in Path("/proc/vmstat").read_text().splitlines())
    return [float(x) for x in a.split(",")] + [
        int(mem["MemAvailable"].split()[0]) // 1024,
        int(vm["pswpin"]),
        int(vm["pswpout"]),
    ]


def checktime(ts=None):
    if (D / "STOP").exists():
        raise Stop("STOP")
    if D.resolve() != D:
        raise Stop("unsafe path")


def room():
    checktime()
    if shutil.disk_usage(D).free < 2**31:
        raise Stop("disk")
    for attempt in range(5):
        checktime()
        scan = sp.run(
            ["du", "-sb", D], capture_output=True, env=dict(os.environ, LC_ALL="C"), timeout=60
        )
        if scan.returncode == 0:
            total = int(scan.stdout.split()[0])
            break
        errors = scan.stderr.decode(errors="replace").splitlines()
        if (
            attempt == 4
            or not errors
            or not all(
                ("No such file or directory" in e and (".partial" in e or ".tmp" in e))
                for e in errors
            )
        ):
            scan.check_returncode()
        append("storage-retry.jsonl", dict(attempt=attempt + 1, errors=errors))
        time.sleep(0.05 * (attempt + 1))
    checktime()
    if shutil.disk_usage(D).free < 2**31:
        raise Stop("disk")
    if total > 4 * 2**30:
        append("alerts.jsonl", dict(bytes=total))
    if total > 4900 * 2**20:
        raise Stop("5 GiB cap")


def refresh():
    dump("heartbeat.json", dict(at=now(), pid=os.getpid(), mono=time.monotonic()))


def lock():
    f = open(D / "lock", "a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def terminate(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(12)
        except sp.TimeoutExpired:
            p.kill()
            p.wait(5)


updated = time.monotonic()


def library_root(dyn):
    if dyn and dyn.get("Q4_GAP_BUILD") == "1":
        return W / "gaps"
    return W / "dynamic" if dyn else BASE


class Server:
    def __init__(
        self,
        k=8,
        alpha=False,
        lib=True,
        ctx=262144,
        cache=5632,
        share=0,
        ngpu=0,
        ub=256,
        native=False,
        lm="none",
        tag="probe",
        effort="high",
        budget=-1,
        dyn=None,
    ):
        gate(
            k in KSET
            and ctx == 262144
            and cache == 5632
            and share == ngpu == 0
            and ub == 256
            and (not alpha or lib),
            "bad configuration",
        )
        self.cfg = locals().copy()
        self.cfg.pop("self")
        gate(not native or k == 8, "native")
        self.ctx = ctx
        self.proc = None
        self.err = ""
        self.low = False
        self.done = threading.Event()
        self.path = D / (tag + "-" + str(time.time_ns()) + ".log")
        self.key = secrets.token_hex(24)
        self.token = D / ("api-" + secrets.token_hex(12))
        self.minfree = 99999
        self.last = time.monotonic()
        self.args = [
            str(X),
            "-lv",
            "4",
            "-m",
            str(MODEL),
            "--alias",
            "q4-study",
            "--host",
            "127.0.0.1",
            "--port",
            "8185",
            "--api-key-file",
            str(self.token),
            "--offline",
            "--no-mmproj",
            "--no-ui",
            "--jinja",
            "--reasoning",
            "on",
            "--reasoning-effort",
            effort,
            "--reasoning-budget",
            str(budget),
            "--no-cache-prompt",
            "--no-cache-idle-slots",
            "--no-context-shift",
            "--device",
            "CUDA0",
            "-c",
            str(ctx),
            "-np",
            "1",
            "-t",
            "8",
            "-tb",
            "8",
            "-b",
            "512",
            "-ub",
            str(ub),
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--cache-ram",
            "0",
            "--timeout",
            "3700",
        ]
        if not native:
            self.args += ["--override-kv", f"qwen4exp.expert_used_count=int:{k}"]
        self.args += [
            "--fit",
            "off",
            "-ngl",
            "all",
            "--load-mode",
            lm,
            "-ot",
            "per_layer_token_embd.weight=CPU",
            "-cmoe",
            "--moe-cache-mib",
            "5632",
            "--moe-cache-cpu-share",
            "0",
        ]
        self.active = "warm"
        self.latest = 0
        libs = [B / "cudart-llama-b13683-bin-ubuntu-cuda-12.8-x64", X.parent]
        if lib:
            libs.insert(0, library_root(dyn) / "lib")
        self.env = dict(
            PATH="/usr/bin:/bin",
            HOME=os.environ["HOME"],
            LANG="C.UTF-8",
            LD_LIBRARY_PATH=":".join(map(str, libs)),
            Q4_TOKEN_ALPHA=str(int(alpha)),
        )
        if dyn:
            self.env.update(dyn)

    def watch(self):
        low = None
        history = []
        tick = 0
        try:
            while not self.done.is_set():
                start = time.monotonic()
                a = gpu()
                history = (history + [a])[-10:]
                self.minfree = min(self.minfree, a[0])
                self.low = a[0] < threshold()
                low = (low or start) if self.low else None
                with open(D / "hardware.csv", "a") as f:
                    f.write(
                        ",".join(map(str, [now(), self.path.name, self.active, self.latest, *a]))
                        + "\n"
                    )
                if tick % 20 == 0:
                    refresh()
                    if tick % 120 == 0:
                        room()
                tick += 1
                if low and start - low >= 30:
                    raise Limit("VRAM sustained pressure")
                if (
                    a[1] >= 86
                    or a[4] < 2048
                    or (
                        len(history) == 10
                        and all(x[6] > y[6] for x, y in zip(history[1:], history))
                    )
                ):
                    raise Stop("temperature, RAM or swap")
                if start - self.last > 3660 or (D / "STOP").exists():
                    raise Stop("watchdog/stop")
                self.done.wait(max(0.05, 1 - time.monotonic() + start))
        except Exception as e:
            self.err = str(e)
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()

    def check(self):
        if self.err:
            if self.err.startswith("VRAM"):
                raise Limit(self.err)
            raise Stop(self.err)
        gate(self.proc.poll() is None, "server exited " + self.path.name)

    def call(self, path, payload=None, timeout=30):
        self.check()
        c = http.client.HTTPConnection("127.0.0.1", 8185, timeout=timeout)
        try:
            c.request(
                "POST" if payload is not None else "GET",
                "/" + path,
                json.dumps(payload).encode() if payload is not None else None,
                {"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
            )
            r = c.getresponse()
            d = r.read()
            if r.status != 200:
                raise Failed(str(r.status) + " " + d[:240].decode(errors="replace"))
            return json.loads(d)
        except Exception:
            self.check()
            raise
        finally:
            c.close()

    def __enter__(self):
        checktime(time.time())
        room()
        gate(gpu()[0] >= load_requirement(), "GPU unavailable")
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 8185))
        with open(self.token, "x") as key:
            key.write(self.key + "\n")
        try:
            with open(self.path, "xb") as f:
                self.proc = sp.Popen(self.args, env=self.env, stdout=f, stderr=sp.STDOUT, cwd=W)
            self.thread = threading.Thread(target=self.watch, daemon=True)
            self.thread.start()
            for _ in range(360):
                self.check()
                try:
                    if self.call("health", timeout=3).get("status") == "ok":
                        break
                except (OSError, Failed):
                    pass
                time.sleep(0.5)
            else:
                raise Failed("load timeout")
            log = self.path.read_text(errors="replace")
            if self.cfg["lib"]:
                gate(
                    str(library_root(self.cfg["dyn"]) / "lib/libllama.so.1")
                    in Path(f"/proc/{self.proc.pid}/maps").read_text(),
                    "library ignored",
                )
            append(
                "loads.jsonl",
                dict(
                    config=self.cfg,
                    args=self.args,
                    log=self.path.name,
                    elapsed=time.monotonic() - self.last,
                    free=gpu()[0],
                ),
            )
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self.done.set()
        if hasattr(self, "thread"):
            self.thread.join(8)
        terminate(self.proc)
        self.token.unlink(missing_ok=True)
        append("released.jsonl", dict(log=self.path.name, minfree=self.minfree, error=self.err))

    def __exit__(self, *exc):
        self.close()
        if self.err:
            self.check()

    def generate(self, payload, timeout=120):
        checktime(time.time())
        while self.low:
            self.check()
            time.sleep(0.3)
        self.last = time.monotonic()
        out = self.call(
            "completion",
            dict(cache_prompt=False, stream=False, return_tokens=True, **payload),
            timeout,
        )
        self.check()
        return out, time.monotonic() - self.last


def init():
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    return lock()


def threshold():
    return 59


def load_requirement():
    return 12262 + 59


def wait_load():
    t = time.monotonic()
    while gpu()[0] < load_requirement():
        checktime()
        refresh()
        if time.monotonic() - t > 60:
            raise Limit("insufficient GPU capacity")
        time.sleep(2)


C = 262144
CFG = ["K08"] + [f"K{k:02d}{a}" for k in KSET[1:] for a in ("", "A")]


def template(s, msg):
    text = s.call(
        "apply-template",
        dict(
            messages=[dict(role="user", content=msg)],
            reasoning_effort=s.cfg["effort"],
            chat_template_kwargs=dict(enable_thinking=True, reasoning_effort=s.cfg["effort"]),
        ),
    )["prompt"]
    gate(
        ("Reasoning effort is set to " + s.cfg["effort"] + ".") in text
        and text.endswith("<think>"),
        "high template",
    )
    return text


def tok(s, text):
    return s.call("tokenize", dict(content=text, add_special=False, parse_special=True))["tokens"]


def validate(s):
    l = s.path.read_text(errors="replace")
    k = s.cfg["k"]
    alpha = s.cfg["alpha"]
    gate(f"n_slots = 1, n_ctx_slot = {s.ctx}," in l and "K (q8_0)" in l and "V (q8_0)" in l, "ctx")
    gate(re.search(r"n_expert_used\s+= " + str(k) + r"\b", l), "K")
    if s.cfg["lib"]:
        for layer in [0, 39]:
            gate(
                f"Q4_GRAPH layer={layer} k={k} denom={8 if alpha else k} alpha={int(alpha)} tokens=1\n"
                in l,
                "graph mismatch",
            )
    if s.cfg["cache"]:
        gate(
            "MoE cache size =" in l and "40 layers: ubatches" in l and "within the graph" in l,
            "dynamic",
        )
    if s.cfg["ngpu"]:
        gate("MoE cache size =" not in l and "CUDA_Host model buffer size" in l, "fixed")


def warm(s):
    prompt = template(s, "請計算 13+18。")
    o, t = s.generate(dict(prompt=prompt, n_predict=24, temperature=0, seed=42))
    validate(s)
    gate(
        o["stop_type"] == "limit" and o["tokens_predicted"] == 24 and not o["truncated"],
        "output limit",
    )
    gate(len(tok(s, prompt)) == o["tokens_evaluated"], "tokenize")
    return o["tokens"]


PARAMS = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repeat_penalty=1.0,
    cache_prompt=False,
    n_predict=-1,
    stream=True,
    return_tokens=True,
)


def classify(stop, truncated, n, p, c):
    if stop == "limit" and truncated and n + p == c:
        return "context"
    if stop == "eos" and not truncated:
        return "eos"
    return "unknown"


def split_answer(content, ids, end, n):
    idx = next((i for i in range(len(ids)) if ids[i : i + len(end)] == end), None)
    if idx is not None:
        return idx if len(ids) == n else None, content.split("</think>", 1)[
            -1
        ].strip() if "</think>" in content else ""
    return (n, "") if "</think>" not in content else (None, content.split("</think>", 1)[1].strip())


def stream(s, payload, limit=3600, closing=None):
    checktime(time.time())
    while s.low:
        s.check()
        time.sleep(0.5)
    s.check()
    h = http.client.HTTPConnection("127.0.0.1", 8185, timeout=limit)
    start = s.last = time.monotonic()
    first = None
    ids = []
    parts = []
    count = 0
    boundary = None
    try:
        h.request(
            "POST",
            "/completion",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + s.key},
        )
        resp = h.getresponse()
        gate(resp.status == 200, "completion HTTP " + str(resp.status))
        for line in resp:
            if (D / "STOP").exists():
                raise Stop("STOP")
            if time.monotonic() - start >= limit:
                raise TimeoutError()
            if not line.startswith(b"data:"):
                continue
            v = json.loads(line[5:])
            if v.get("stop"):
                s.check()
                if boundary is not None:
                    v["thought_n"] = boundary[0]
                    v["answer"] = "".join(parts[boundary[1] :]).strip()
                return v, ids, "".join(parts), first, time.monotonic() - start
            if v.get("tokens"):
                if first is None:
                    first = time.monotonic() - start
                ids.extend(v["tokens"])
                # Special tags may have an empty text piece. Use the token ID;
                # count with the engine's offset even for buffered UTF-8 bytes.
                if closing and v["tokens"] == closing and boundary is None:
                    boundary = (v["tokens_predicted"] - 1, len(parts) + 1)
            parts.append(v.get("content", ""))
            count = v.get("tokens_predicted", count)
            s.latest = count
        s.check()
        raise ConnectionError("stream incomplete")
    except TimeoutError:
        return (
            dict(stop_type="timeout", tokens_predicted=count, truncated=False),
            ids,
            "".join(parts),
            first,
            time.monotonic() - start,
        )
    finally:
        h.close()
