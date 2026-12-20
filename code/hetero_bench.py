"""
Phase 2 heterogeneous-computing items (17_Heterogeneous_AI_Computing) as S-run measurements on the RTX 4070 Laptop.
This validates the measurement harness and gives laptop numbers; it is NOT a Jetson / Edge-PC / driving-stack result.

Workload models (trained in Phase 2 D1, random weights if a checkpoint is missing - latency does not depend on them):
  det  CenterNet ResNet-18 608 px (results/base_fp32)       seg  Fast-SCNN 608 px (results/seg_fastscnn)
  pol  flow-matching policy MLP, 10 sampling steps (results/pol_flow), else the same MLP with random weights

  budget     GPU_Resource_Budgeting: per model p50 / p95 latency (batch 1, 200 runs after 20 warm-up), peak VRAM,
             and all three resident together (total VRAM, sequential frame time)
  concurrent Concurrent_Workload_Validation: det and seg in two threads / CUDA streams for 60 s vs each alone
             (p95 latency, throughput, slowdown)
  schedule   Dynamic_Model_Scheduling: det requests at 10 Hz (deadline 100 ms) while seg runs back-to-back;
             FIFO (one shared stream) vs priority (det on a high-priority stream); deadline-miss rate, p95
  async      Asynchronous_Policy_Execution: 50 Hz control loop consuming 16-action chunks; the chunk producer is
             det + policy; synchronous (produce when empty, inside the loop) vs asynchronous (background thread
             refills at half chunk); loop-period p95 jitter and missed 20 ms ticks
  power      Power_Thermal_Optimization: det back-to-back for N minutes, nvidia-smi every 2 s (power, temperature,
             SM clock, utilisation); throughput first vs last minute (thermal throttling)
  membw      Memory_Bandwidth_Budgeting: device-to-device and pinned host-to-device bandwidth, and the activation
             memory of each model at batch 1 / 4
Pass (S-run): the measurement completes with finite outputs (value 1.0).
"""

import argparse
import json
import subprocess
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

import p2common as P


def load_models(dev):
    import det_train as D
    from seg_models import build
    from policy_pusht import Net
    a = argparse.Namespace(device=str(dev), max_train=None, max_test=None, img=608, name="bench", eval_bs=1,
                           workers=0, pbn_images=8)
    ctx = D.Ctx(a)
    info = {}
    try:
        det = D.load(ctx, P.RESULTS / "base_fp32" / "model.pth")
        info["det"] = "base_fp32"
    except FileNotFoundError:
        det, info["det"] = D.new_model(ctx), "random"
    seg = build("fastscnn", 37).to(dev)
    p = P.RESULTS / "seg_fastscnn" / "model.pth"
    if p.is_file():
        seg.load_state_dict(torch.load(p, map_location=dev))
        info["seg"] = "seg_fastscnn"
    else:
        info["seg"] = "random"
    pol = Net(36, 2).to(dev)
    p = P.RESULTS / "pol_flow" / "model.pth"
    try:
        pol.load_state_dict(torch.load(p, map_location=dev))
        info["pol"] = "pol_flow"
    except Exception:      # noqa: BLE001
        info["pol"] = "random"
    for m in (det, seg, pol):
        m.eval()
    return {"det": det, "seg": seg, "pol": pol}, info


def runner(models, name, dev, img=608):
    m = models[name]
    if name == "pol":
        obs = torch.zeros(1, 36, device=dev)

        def f():
            x = torch.randn(1, 16, 2, device=dev)
            for i in range(10):
                x = x + m(x, obs, torch.full((1,), i / 10, device=dev)) / 10
            return x
        return f
    x = torch.rand(1, 3, img, img, device=dev)
    return lambda: m(x)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timeit(fn, dev, n=200, warm=None):
    warm = min(20, n) if warm is None else warm
    with torch.no_grad():
        for _ in range(warm):
            fn()
        sync(dev)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            out = fn()
            sync(dev)
            ts.append((time.perf_counter() - t) * 1000)
    o = out if torch.is_tensor(out) else (out["hm"] if isinstance(out, dict) else out[0])
    return np.array(ts), bool(torch.isfinite(o).all())


def pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def m_budget(models, dev, a):
    out, ok = {}, True
    for k in models:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ts, fin = timeit(runner(models, k, dev), dev, a.n)
        ok &= fin
        out[k] = {"p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95),
                  "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if dev.type == "cuda" else None,
                  "params_m": round(sum(p.numel() for p in models[k].parameters()) / 1e6, 2)}
    fns = [runner(models, k, dev) for k in models]
    ts, _ = timeit(lambda: [f() for f in fns][0], dev, a.n)
    out["all_sequential_frame"] = {"p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95),
                                   "resident_vram_mb": round(torch.cuda.memory_allocated() / 2 ** 20, 1)
                                   if dev.type == "cuda" else None}
    return out, ok


def loop_thread(fn, dev, stream, stop, lat):
    with torch.no_grad():
        while not stop.is_set():
            t = time.perf_counter()
            if stream is not None:
                with torch.cuda.stream(stream):
                    fn()
                stream.synchronize()
            else:
                fn()
            lat.append((time.perf_counter() - t) * 1000)


class _Op:
    """One model kept busy on its own CUDA stream from a single host thread (v2: no Python threads - the v1 thread
    version hung until the 30-min kill on the laptop). Completion is polled with CUDA events."""

    def __init__(self, fn, dev, stream):
        self.fn, self.dev, self.s = fn, dev, stream
        self.ev, self.t0, self.lat = None, None, []

    def submit(self):
        self.t0 = time.perf_counter()
        if self.s is not None:
            with torch.cuda.stream(self.s):
                self.fn()
            self.ev = torch.cuda.Event()
            self.ev.record(self.s)
        else:
            self.fn()
            self.ev = None

    def done(self):
        return self.ev is None or self.ev.query()

    def collect(self):
        self.lat.append((time.perf_counter() - self.t0) * 1000)


def _stream(dev, priority=0):
    return torch.cuda.Stream(priority=priority) if dev.type == "cuda" else None


def busy_loop(ops, seconds):
    with torch.no_grad():
        for o in ops:
            o.submit()
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            idle = True
            for o in ops:
                if o.done():
                    o.collect()
                    o.submit()
                    idle = False
            if idle:
                time.sleep(0.0002)
        sync(ops[0].dev)


def m_concurrent(models, dev, a):
    res = {}
    for k in ("det", "seg"):
        o = _Op(runner(models, k, dev), dev, _stream(dev))
        busy_loop([o], min(a.seconds, 20))
        l = np.array(o.lat[3:])
        res[f"{k}_alone_p95_ms"], res[f"{k}_alone_fps"] = pct(l, 95), round(len(l) / min(a.seconds, 20), 1)
    ops = {k: _Op(runner(models, k, dev), dev, _stream(dev)) for k in ("det", "seg")}
    busy_loop(list(ops.values()), a.seconds)
    for k, o in ops.items():
        l = np.array(o.lat[3:])
        res[f"{k}_concurrent_p95_ms"] = pct(l, 95)
        res[f"{k}_concurrent_fps"] = round(len(l) / a.seconds, 1)
        res[f"{k}_slowdown_p95"] = round(res[f"{k}_concurrent_p95_ms"] / max(res[f"{k}_alone_p95_ms"], 1e-6), 2)
    res["method"] = "two CUDA streams, one host thread, event polling"
    return res, all(len(o.lat) > 10 for o in ops.values())


def m_schedule(models, dev, a):
    res = {}
    for mode in ("fifo", "priority"):
        s_seg = _stream(dev, 0)
        s_det = s_seg if mode == "fifo" else _stream(dev, -1)
        seg = _Op(runner(models, "seg", dev), dev, s_seg)
        det = runner(models, "det", dev)
        lat, n_seg = [], 0
        with torch.no_grad():
            seg.submit()
            t_end = time.perf_counter() + a.seconds
            nxt = time.perf_counter()
            while time.perf_counter() < t_end:
                if seg.done():
                    seg.collect()
                    n_seg += 1
                    seg.submit()
                if time.perf_counter() >= nxt:
                    t = time.perf_counter()
                    if s_det is not None:
                        with torch.cuda.stream(s_det):
                            det()
                        s_det.synchronize()      # fifo: waits behind the queued segmentation work
                    else:
                        det()
                    lat.append((time.perf_counter() - t) * 1000)
                    nxt += 0.1
                else:
                    time.sleep(0.0002)
            sync(dev)
        l = np.array(lat)
        res[mode] = {"det_p50_ms": pct(l, 50), "det_p95_ms": pct(l, 95), "deadline_miss": round(float((l > 100).mean()), 4),
                     "requests": len(l), "seg_fps": round(n_seg / a.seconds, 1)}
    res["method"] = "det at 10 Hz (deadline 100 ms) + seg back-to-back; fifo = one stream, priority = det on a high-priority stream"
    return res, all(r["requests"] > 5 for r in res.values() if isinstance(r, dict))


def m_async(models, dev, a):
    det, pol = runner(models, "det", dev), runner(models, "pol", dev)

    def produce():
        with torch.no_grad():
            det()
            c = pol()
        sync(dev)
        return list(c[0].cpu())
    res = {}
    for mode in ("sync", "async"):
        buf, lock, periods, misses = [], threading.Lock(), [], 0
        stop = threading.Event()
        if mode == "async":
            def worker():
                while not stop.is_set():
                    with lock:
                        need = len(buf) <= 8
                    if need:
                        c = produce()
                        with lock:
                            buf.extend(c)
                    else:
                        time.sleep(0.001)
            th = threading.Thread(target=worker)
            th.start()
        t_end = time.perf_counter() + a.seconds
        last = time.perf_counter()
        nxt = last + 0.02
        starve = 0
        while time.perf_counter() < t_end:
            while time.perf_counter() < nxt:
                time.sleep(0.0002)
            now = time.perf_counter()
            periods.append((now - last) * 1000)
            last = now
            if mode == "sync":
                if not buf:
                    buf.extend(produce())
                buf.pop(0)
            else:
                with lock:
                    if buf:
                        buf.pop(0)
                    else:
                        starve += 1
            if time.perf_counter() - nxt > 0.02:
                misses += 1
            nxt += 0.02
        stop.set()
        if mode == "async":
            th.join()
        p = np.array(periods[5:])
        res[mode] = {"period_p50_ms": pct(p, 50), "period_p95_ms": pct(p, 95), "period_max_ms": pct(p, 100),
                     "missed_ticks": misses, "starved_ticks": starve, "ticks": len(p)}
    return res, all(r["ticks"] > 10 for r in res.values())


def smi():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        return [float(x) for x in q.strip().split(",")[:4]]
    except Exception:      # noqa: BLE001
        return None


def m_power(models, dev, a):
    det = runner(models, "det", dev)
    samples, per_min = [], []
    t0 = time.perf_counter()
    last_s, n_min, t_min = t0, 0, t0
    with torch.no_grad():
        while time.perf_counter() - t0 < a.minutes * 60:
            det()
            sync(dev)
            n_min += 1
            now = time.perf_counter()
            if now - last_s >= 2:
                s = smi()
                if s:
                    samples.append(s)
                last_s = now
            if now - t_min >= 60:
                per_min.append(n_min / (now - t_min))
                n_min, t_min = 0, now
    s = np.array(samples) if samples else np.zeros((0, 4))
    res = {"fps_per_minute": [round(x, 1) for x in per_min],
           "throttle_pct": round(100 * (1 - per_min[-1] / per_min[0]), 1) if len(per_min) > 1 else None}
    if len(s):
        res.update(power_w_mean=round(float(s[:, 0].mean()), 1), power_w_max=round(float(s[:, 0].max()), 1),
                   temp_c_start=float(s[0, 1]), temp_c_end=float(s[-1, 1]), sm_clock_start=float(s[0, 2]),
                   sm_clock_end=float(s[-1, 2]), util_mean=round(float(s[:, 3].mean()), 1), samples=len(s))
    return res, len(per_min) >= 1


def m_membw(models, dev, a):
    res = {}
    if dev.type == "cuda":
        x = torch.empty(256 * 2 ** 20, dtype=torch.float32, device=dev)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            y = x.clone()
        torch.cuda.synchronize()
        res["d2d_gb_s"] = round(20 * 2 * x.numel() * 4 / (time.perf_counter() - t) / 1e9, 1)
        del y
        h = torch.empty(64 * 2 ** 20, dtype=torch.float32).pin_memory()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            h.to(dev, non_blocking=True)
        torch.cuda.synchronize()
        res["h2d_pinned_gb_s"] = round(10 * h.numel() * 4 / (time.perf_counter() - t) / 1e9, 1)
        del x, h
    for k in ("det", "seg"):
        for bs in (1, 4):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                models[k](torch.rand(bs, 3, 608, 608, device=dev))
            sync(dev)
            if dev.type == "cuda":
                res[f"{k}_bs{bs}_activation_mb"] = round((torch.cuda.max_memory_allocated() - base) / 2 ** 20, 1)
    return res, True


MODES = {"budget": ("GPU_Resource_Budgeting", m_budget), "concurrent": ("Concurrent_Workload_Validation", m_concurrent),
         "schedule": ("Dynamic_Model_Scheduling", m_schedule), "async": ("Asynchronous_Policy_Execution", m_async),
         "power": ("Power_Thermal_Optimization", m_power), "membw": ("Memory_Bandwidth_Budgeting", m_membw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODES))
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    item, fn = MODES[a.mode]

    def body(job):
        dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cudnn.benchmark = True
        models, info = load_models(dev)
        res, ok = fn(models, dev, a)
        job.extra(item=item, weights=info, device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                  results=res, note="RTX 4070 Laptop harness check, not a target-device (Orin / Thor / Edge PC) result")
        print(json.dumps(res, indent=1)[:1500])
        job.finish(1.0 if ok else 0.0, "ok" if ok else "fail", "" if ok else "incomplete_measurement")

    P.run_guarded(lambda: P.Job(a.name, "HET", "S-run", "measurement_ok", baseline=None,
                                criteria={"metric_min": 1.0}), body)


if __name__ == "__main__":
    main()
