from core import *
import numpy as np, gzip

slot = W / "routes.f64"


def memory(fresh=False):
    arr = np.memmap(slot, dtype="<f8", mode="w+" if fresh else "r+", shape=(5120 + 80 * 128 * 25,))
    return (
        arr[:2560].reshape(80, 32),
        arr[2560:5120].reshape(80, 32),
        arr[5120:].reshape(80, 128, 25),
    )


def configure(cfg, l, u, a, table=None, skip=True):
    ctr, t, raw = memory(True)
    assert l in KSET and u in KSET and l <= u
    if table is not None:
        t[:] = table
    t[:, 25] = l
    t[:, 29] = int(cfg[1])
    t[:, 30] = 20261226
    t.flush()
    return dict(k=u, alpha=a, dyn={"Q4_ROUTE": str(slot)} | ({"Q4_SKIP": "1"} if skip else {}))


def params(cfg):
    if cfg in GAPS:
        kw = configure(cfg, 8, 16, False, skip=True)
        kw["dyn"]["Q4_GAP_BUILD"] = "1"
        return kw
    obj = read("routes.json")
    return configure(cfg, obj["l"], obj["u"], obj["alpha"], obj["tables"][cfg], obj["skip"])


def reset(s, seed=20261226):
    a, t, raw = memory()
    a[:] = 0
    t[:, 30] = seed
    if t[0, 29] == 0:
        raw[:] = 0
    a.flush()


def snapshot(s, tag):
    a, t, raw = memory()
    h = a.copy()
    gate(h[:, 27].sum() == 0 and (h[:, 25].reshape(2, 40).sum(axis=0) > 0).all(), "routing stats")
    lo = int(t[0, 25])
    u = s.cfg["k"]
    gate((h[:, :lo] == 0).all() and (h[:, u + 1 : 25] == 0).all(), "routing bounds")
    gate(np.all(h[:, 25] == h[:, :25].sum(1)), "count")
    skip = "Q4_SKIP" in s.cfg["dyn"]
    if skip:
        gate(
            (h[40:, 28] == h[40:, 26]).all() and (h[40:, 29] == h[40:, 25] * u).all(),
            "decode active slots",
        )
    else:
        gate(h[:, 28:30].sum() == 0, "mask")
    dest = D / "routes"
    dest.mkdir(exist_ok=True)
    f = dest / (tag + ".npz")
    np.savez_compressed(f, hist=h.astype(np.int64), seed=t[0, 30])
    o = dict(
        raw=f.name,
        sha=sha(f),
        mask_prefill=True,
        decode_skip=skip,
        cache_lookup_width=u,
        prefill_hist=h[:40, :25].sum(0).tolist(),
        decode_hist=h[40:, :25].sum(0).tolist(),
        mean=float(h[:, 26].sum() / h[:, 25].sum()),
        decode_slots=int(h[:, 28].sum()),
        count=h[:, 25].sum(),
        bounds=[lo, u],
        classifier="decode = single-token graph; includes possible final one-token prefill microbatch",
    )
    return o


def predict(weights, h, t, mode, l, u, v):
    if mode == 1:
        k = (np.cumsum(weights, axis=-1) < v).sum(-1) + 1
    if mode == 2:
        k = (weights >= v * weights[..., 7, None]).sum(-1)
    if mode == 3:
        k = np.floor(
            (h - t[:, None, 27]) / np.maximum(0.02, t[:, None, 28]) * (u - l) / 4
            + (u + l) / 2
            + v
            + 0.5
        )
    if mode == 4:
        gaps = (weights[..., l - 1 : u - 1] - weights[..., l:]) / np.maximum(
            1e-30, weights[..., l - 1 : u - 1]
        )
        hit = gaps >= v
        k = np.where(hit.any(-1), np.argmax(hit, -1) + l, u)
    return np.clip(k, l, u).astype(int)


def fit(samples, l, u):
    w = samples[:, :, :u]
    h = samples[:, :, 24]
    mask = w[:, :, 0] > 0
    assert mask.any(axis=1).all()
    t = np.zeros((80, 32))
    t[:, 25] = l
    t[:, 27] = np.nanmean(np.where(mask, h, np.nan), axis=1)
    t[:, 28] = np.nanstd(np.where(mask, h, np.nan), axis=1)
    tables = {}
    parts = []
    trials = []
    target = (l + u) / 2
    for mode in range(1, 5):
        z = t.copy()
        low, high = (-float(u - l), float(u - l)) if mode == 3 else (0.0, 1.0)
        best = None
        for _ in range(16):
            v = (low + high) / 2
            k = predict(w, h, z, mode, l, u, v)
            avg = k[40:][mask[40:]].mean()
            trials.append([mode, v, float(avg)])
            diff = abs(avg - target)
            if best is None or diff < best[0]:
                best = diff, v, k
            if (avg < target) == (mode != 2):
                low = v
            else:
                high = v
        diff, v, k = best
        z[:, 26] = v
        z[:, 29] = mode
        parts.append(np.array([np.bincount(a[m], minlength=25) / m.sum() for a, m in zip(k, mask)]))
        tables["D" + str(mode)] = z.tolist()
    z = t.copy()
    z[:, 29] = 5
    z[:, :25] = np.mean(parts, 0).cumsum(axis=1)
    tables["D5"] = z.tolist()
    return tables, trials


GAPS = ("D6", "D7", "D8")


def calibration(r, l, u, alpha):
    cal = r.split("cal")
    saved = D / "calibration"
    saved.mkdir(exist_ok=True)
    if not (D / "routes.json").exists():
        wait_load()
        with Server(tag="route-cal", **configure("D0", l, u, alpha, skip=False)) as s:
            warm(s)
            for q in cal.values():
                checktime()
                fn = saved / (q["id"] + ".npz")
                if fn.exists():
                    continue
                ids = tok(s, template(s, q["prompt"]))
                reset(s, q["seed"])
                s.active = q["id"]
                o, wall = s.generate(
                    dict(
                        {
                            k: v
                            for k, v in PARAMS.items()
                            if k not in ("stream", "return_tokens", "cache_prompt")
                        },
                        prompt=ids,
                        seed=q["seed"],
                        n_predict=256,
                    ),
                    600,
                )
                gate(o["tokens_evaluated"] == len(ids), "calibration prompt")
                stat = snapshot(s, "cal-" + q["id"])
                raw = memory()[2]
                # Keep deterministic reservoir samples, no model-wide logits.
                tmp = fn.with_suffix(".partial")
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, sample=raw.astype("f4"))
                tmp.replace(fn)
                append(
                    "calibration.jsonl",
                    dict(
                        id=q["id"],
                        seed=q["seed"],
                        p=len(ids),
                        n=o["tokens_predicted"],
                        seconds=wall,
                        stat=stat,
                        sha=sha(fn),
                        limit=256,
                        stop=o["stop_type"],
                    ),
                )
        a = [np.load(saved / (q["id"] + ".npz"))["sample"] for q in cal.values()]
        samples = np.concatenate(a, axis=1)
        tables, trials = fit(samples, l, u)
        dump(
            "routes.json",
            dict(
                l=l,
                u=u,
                alpha=alpha,
                tables=tables,
                grid=trials,
                at=now(),
                skip=True,
                samples=len(a),
                target=(l + u) / 2,
                training="D0 pilot top-U, independent calibration only, layer x batch histogram; report actual deviations >0.5 separately",
                D4="first relative adjacent gap at or above threshold, U if absent",
            ),
        )
    gate(
        (l, u, alpha) == tuple(read("routes.json")[k] for k in ("l", "u", "alpha")),
        "route lock drift",
    )


def summarize(res):
    obj = read("routes.json")
    sums = {}
    for cfg in [*obj["tables"], *GAPS]:
        a = [x for x in res.values() if x["cfg"] == cfg and x["stage"] == "3"]
        if not a:
            continue
        hist = np.zeros((80, 25))
        # Use only committed calls, even if a grading attempt was interrupted.
        for x in a:
            with gzip.open(D / x["path"]) as f:
                calls = json.load(f)["calls"]
            for call in calls:
                turn = call["route"]
                path = D / "routes" / turn["raw"]
                gate(sha(path) == turn["sha"], "route file checksum")
                hist += np.load(path)["hist"][:, :25]
        avg = [float((x @ np.arange(25)).sum() / x.sum()) for x in [hist[:40], hist[40:]]]
        sums[cfg] = dict(
            hist=hist.tolist(),
            prefill=avg[0],
            decode=avg[1],
            target=None if cfg in GAPS else obj["target"],
            deviation=None if cfg in GAPS else avg[1] - obj["target"],
            unequal_budget=cfg in GAPS or abs(avg[1] - obj["target"]) > 0.5,
            decode_skip=obj["skip"],
            prefill_mask_only=True,
        )
    dump("routing-costs.json", sums)
