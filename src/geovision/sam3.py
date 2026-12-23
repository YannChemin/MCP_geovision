# SPDX-License-Identifier: Unlicense
"""SAM 3 concept segmentation through sam3cl (OpenCL), as a background pass behind YOLO.

YOLO answers at once; SAM 3 gives the detailed answer: every instance of
every concept prompt (all vehicles and roofs by default, see concepts.py),
on true colour and, for a spectral cube, on the band composites. Because a
full pass costs minutes to tens of minutes, it only runs where the GPU can
carry it:

1. ``devices()``: the OpenCL devices sam3cl sees, with its profile
   (cpu, igpu, dgpu, egpu) and memory;
2. ``benchmark()``: a small test (one synthetic image, 1 then 5 prompts)
   that measures the fixed cost per call (model load, image encoder) and the
   cost per prompt, cached per device, sam3cl version and power state;
3. ``capability()``: the estimated time of a full pass from those figures,
   and whether the device takes the heavy load;
4. ``launch()``: a detached worker (``python -m geovision.sam3 <job>``),
   one at a time on the GPU (a file lock queues the others), writing partial
   results after every pass and its progress to MetaMonitor
   (https://github.com/YannChemin/MetaMonitor); ``status()`` reads it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .util import CACHE_DIR, mm_slot, which

HEAVY_MAX_S = float(os.environ.get("GEOVISION_SAM3_MAX_S", 3600))  # A full pass longer than this is not launched.
MIN_GPU_GIB = 6.0  # SAM 3 weights are 3.4 GB in fp32, plus activations.
TILE = 1008  # SAM 3's input side; larger images are tiled so small objects survive.
TILE_ABOVE = 1600


def root() -> Path:
    d = CACHE_DIR / "sam3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def exe() -> str | None:
    return os.environ.get("GEOVISION_SAM3CL") or which("sam3cl")


def version() -> str:
    try:
        return subprocess.run([exe(), "-V"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError, TypeError):
        return "?"


_DEV = re.compile(r"^\s+(\d+:\d+)\s+(.+?)\s+\[(\w+):[^;]*;\s*(\d+) compute units, ([\d.]+) GiB, max buffer ([\d.]+) GiB(.*)\]")


def parse_devices(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = _DEV.match(line)
        if m:
            out.append(
                {
                    "spec": m.group(1),
                    "name": m.group(2),
                    "profile": m.group(3),
                    "compute_units": int(m.group(4)),
                    "mem_gib": float(m.group(5)),
                    "max_buffer_gib": float(m.group(6)),
                    "fp16": "fp16" in m.group(7),
                }
            )
    return out


def devices() -> list[dict]:
    if not exe():
        return []
    try:
        r = subprocess.run([exe(), "--list-devices"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_devices(r.stdout + r.stderr)


def pick_gpu(devs: list[dict]) -> dict | None:
    """GEOVISION_SAM3_DEVICE (a spec or name substring) if set, else the first GPU, the largest first."""
    want = os.environ.get("GEOVISION_SAM3_DEVICE")
    if want:
        return next((d for d in devs if d["spec"] == want or want.lower() in d["name"].lower()), None)
    gpus = [d for d in devs if d["profile"] in ("igpu", "dgpu", "egpu")]
    return max(gpus, key=lambda d: (d["profile"] == "dgpu", d["mem_gib"]), default=None)


def power_state() -> str:
    """ac or battery (benchmarks taken on battery are throttled; never compare across)."""
    try:
        for f in Path("/sys/class/power_supply").glob("*/online"):
            if (f.parent / "type").read_text().strip() == "Mains":
                return "ac" if f.read_text().strip() == "1" else "battery"
    except OSError:
        pass
    return "unknown"


def _bench_image() -> Path:
    from PIL import Image, ImageDraw

    p = root() / "bench.png"
    if not p.exists():
        im = Image.new("RGB", (512, 512), (110, 130, 90))
        dr = ImageDraw.Draw(im)
        for i in range(6):
            x, y = 40 + 75 * i, 60 + 50 * (i % 3)
            dr.rectangle([x, y, x + 40, y + 20], fill=(200, 30 + 30 * i, 40))
            dr.rectangle([x, 330, x + 55, 400], fill=(150, 70, 50))
        im.save(p)
    return p


def run(image: Path, prompts: list[str], device: str, threshold: float = 0.5, tile: int | None = None) -> list[dict]:
    """sam3cl text-prompt pass on one image: objects as {cls, conf, box, area_m2, point, polygon}."""
    out = root() / f"run_{os.getpid()}_{time.time_ns()}.json"
    cmd = [exe(), "-n", "-q", "-d", device, "-t", ",".join(prompts), "--threshold", str(threshold), "-f", "json"]
    if tile:
        cmd += ["--tile", str(tile)]
    cmd += ["-o", str(out), str(image)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"sam3cl failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}")
        doc = json.loads(out.read_text())
    finally:
        out.unlink(missing_ok=True)
    objs = []
    for o in doc.get("objects", []):
        d = {"cls": o["prompt"], "conf": float(o.get("score", 0)), "box": [float(v) for v in o["box"]]}
        for k in ("area_m2", "point", "polygon", "pixels"):
            if k in o:
                d[k] = o[k]
        objs.append(d)
    return objs


def benchmark(force: bool = False) -> dict:
    """Small test on the chosen GPU: fixed cost per call and cost per prompt, cached."""
    if not exe():
        return {"ok": False, "reason": "sam3cl is not installed."}
    gpu = pick_gpu(devices())
    if not gpu:
        return {"ok": False, "reason": "No OpenCL GPU found by sam3cl (only CPU devices)."}
    key = f"{gpu['spec']}|{gpu['name']}|{version()}|{power_state()}"
    cache = root() / "bench.json"
    if not force and cache.exists():
        b = json.loads(cache.read_text())
        if b.get("key") == key:
            return b
    img = _bench_image()
    times = {}
    try:
        for n in (1, 5):
            t = time.perf_counter()
            run(img, ["car", "roof", "boat", "aeroplane", "tree"][:n], gpu["spec"])
            times[n] = time.perf_counter() - t
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"ok": False, "reason": f"Benchmark failed on {gpu['name']}: {exc}", "device": gpu}
    per = max(0.05, (times[5] - times[1]) / 4)
    b = {
        "ok": True,
        "key": key,
        "device": gpu,
        "power": power_state(),
        "fixed_s": round(max(0.0, times[1] - per), 2),
        "per_prompt_s": round(per, 2),
        "measured": {f"{k}_prompts_s": round(v, 2) for k, v in times.items()},
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    cache.write_text(json.dumps(b, indent=1))
    return b


def estimate_s(bench: dict, n_prompts: int, n_passes: int) -> float:
    return n_passes * (bench["fixed_s"] + n_prompts * bench["per_prompt_s"])


def capability(n_prompts: int | None = None, n_passes: int = 13, force: bool = False) -> dict:
    """Whether the GPU takes a full SAM 3 pass, from the benchmark."""
    from .concepts import sam3_default_concepts

    n_prompts = n_prompts or len(sam3_default_concepts())
    b = benchmark(force)
    if not b.get("ok"):
        return {"heavy": False, "reason": b["reason"], **({"device": b["device"]} if b.get("device") else {})}
    gpu = b["device"]
    est = estimate_s(b, n_prompts, n_passes)
    out = {
        "device": f"{gpu['name']} ({gpu['spec']}, {gpu['profile']}, {gpu['mem_gib']} GiB)",
        "device_spec": gpu["spec"],
        "benchmark": {k: b[k] for k in ("fixed_s", "per_prompt_s", "power", "date")},
        "estimate_one_pass_s": round(estimate_s(b, n_prompts, 1)),
        "estimate_full_s": round(est),
        "prompts": n_prompts,
        "passes": n_passes,
    }
    if gpu["mem_gib"] < MIN_GPU_GIB:
        return {**out, "heavy": False, "reason": f"{gpu['mem_gib']} GiB of GPU memory, below {MIN_GPU_GIB}."}
    if est > HEAVY_MAX_S:
        return {
            **out,
            "heavy": False,
            "reason": f"A full pass would take about {est / 60:.0f} min (limit {HEAVY_MAX_S / 60:.0f}).",
        }
    note = " Benchmarked on battery: times are throttled." if b["power"] == "battery" else ""
    return {**out, "heavy": True, "reason": f"GPU takes a full pass in about {est / 60:.0f} min.{note}"}


def _job_id(path: Path, prompts: list[str]) -> str:
    st = path.stat()
    h = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{','.join(prompts)}".encode()).hexdigest()
    return h[:12]


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def status(job: str) -> dict:
    d = root() / "jobs" / job
    f = d / "status.json"
    if not f.exists():
        return {"job": job, "state": "unknown", "reason": "No such SAM 3 job."}
    s = json.loads(f.read_text())
    if s["state"] in ("queued", "running") and not _alive(s.get("pid")):
        s["state"] = "failed"
        s["reason"] = s.get("reason") or "The worker died."
    return s


def launch(path: Path, overhead: bool = True, prompts: list[str] | None = None, cube: bool | None = None) -> dict:
    """Start (or find) the background SAM 3 job for an image, if the GPU takes it."""
    from .concepts import sam3_default_concepts

    prompts = list(dict.fromkeys((prompts or []) + sam3_default_concepts()))
    if cube is None:
        from .describe import _n_wavelengths

        cube = _n_wavelengths(path) >= 6
    n_passes = 13 if cube else 1
    cap = capability(len(prompts), n_passes)
    if not cap["heavy"]:
        return {"state": "off", "capability": cap, "reason": cap["reason"]}
    job = _job_id(path, prompts)
    d = root() / "jobs" / job
    if (d / "status.json").exists():
        s = status(job)
        if s["state"] in ("queued", "running", "done"):
            return {**s, "capability": cap, "how": f"detailed_objects(job='{job}')"}
    d.mkdir(parents=True, exist_ok=True)
    spec = {
        "path": str(path),
        "overhead": overhead,
        "prompts": prompts,
        "cube": cube,
        "device": cap["device_spec"],
        "estimate_s": cap["estimate_full_s"],
    }
    (d / "job.json").write_text(json.dumps(spec, indent=1))
    _write_status(d, {"job": job, "state": "queued", "pid": None, "done": 0, "total": n_passes})
    log = open(d / "worker.log", "w")  # noqa: SIM115  # Handed to the detached worker.
    p = subprocess.Popen(
        [sys.executable, "-m", "geovision.sam3", str(d)],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    _write_status(d, {"job": job, "state": "queued", "pid": p.pid, "done": 0, "total": n_passes})
    return {
        "job": job,
        "state": "queued",
        "estimate_s": cap["estimate_full_s"],
        "capability": cap,
        "how": f"detailed_objects(job='{job}') for the detailed answer; YOLO's answer stands meanwhile.",
    }


def _write_status(d: Path, s: dict) -> None:
    tmp = d / ".status.json"
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, d / "status.json")


def run_job(d: Path) -> dict:
    """Worker body: wait for the GPU, then true colour first and the composites after it."""
    from PIL import Image as PILImage

    from . import composites
    from .describe import _pixel_m, summarise_objects

    spec = json.loads((d / "job.json").read_text())
    job = d.name
    slot = f"geovision-sam3-{job}"
    base = {"job": job, "pid": os.getpid(), "path": spec["path"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    lock = open(root() / "gpu.lock", "w")  # noqa: SIM115  # Held for the whole job.
    _write_status(d, {**base, "state": "queued", "done": 0, "total": 13 if spec["cube"] else 1})
    mm_slot(slot, f"SAM 3 {Path(spec['path']).name}", 0, 1, "waiting for the GPU", "paused")
    fcntl.flock(lock, fcntl.LOCK_EX)
    t0 = time.time()
    _write_status(d, {**base, "state": "running", "done": 0, "total": 13 if spec["cube"] else 1})
    if spec["cube"]:
        comps = composites.write(Path(spec["path"]), d / "composites", 2048)
        passes = [(c["name"], Path(c["file"])) for c in comps]
    else:
        passes = [("true_colour", Path(spec["path"]))]
    w, h = PILImage.open(passes[0][1]).size
    px_m = _pixel_m(passes[0][1])
    tile = TILE if max(w, h) > TILE_ABOVE else None
    per: dict[str, list[dict]] = {}
    runs = []
    try:
        for i, (name, img) in enumerate(passes):
            mm_slot(slot, f"SAM 3 {Path(spec['path']).name}", i, len(passes), f"{name} ({len(spec['prompts'])} prompts)")
            t = time.time()
            per[name] = run(img, spec["prompts"], spec["device"], tile=tile)
            runs.append({"composite": name, "objects": len(per[name]), "seconds": round(time.time() - t, 1)})
            merged = composites.merge(per)
            res = {
                **base,
                "state": "running" if i + 1 < len(passes) else "done",
                "done": i + 1,
                "total": len(passes),
                "elapsed_s": round(time.time() - t0),
                "detector": "SAM 3 (sam3cl, OpenCL)",
                "prompts": len(spec["prompts"]),
                "passes": runs,
                "objects": merged,
                "summary": summarise_objects(composites.for_summary(merged) if spec["cube"] else merged, w, h, px_m),
                "false_colour_only": sum(o["false_colour_only"] for o in merged) if spec["cube"] else 0,
                "size_px": [w, h],
                "pixel_m": px_m,
            }
            _write_status(d, res)
        mm_slot(slot, f"SAM 3 {Path(spec['path']).name}", 1, 1, f"{len(merged)} objects", "done")
        return res
    except Exception as exc:
        _write_status(d, {**base, "state": "failed", "reason": f"{type(exc).__name__}: {exc}", "passes": runs})
        mm_slot(slot, f"SAM 3 {Path(spec['path']).name}", 0, 1, str(exc), "failed")
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))
