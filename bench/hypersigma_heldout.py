# SPDX-License-Identifier: Unlicense
"""HyperSIGMA held-out test on the expeSiteAlpha drone cube: features window by window, then a linear
probe scored on tiles it was not fitted on.

The geovision tool ``hyper_probe`` fits and scores ``hscl probe`` on the same
tiles (in-sample). Here the labelled block of ``cls_final`` is covered with
windows small enough for the machine's free memory; ``hscl features`` writes
one fused feature per 64 x 64 tile in each window, and the per-tile reference
is the majority ``cls_final`` class. The probe is then scored by spatial
cross-validation: whole windows are held out, so neighbouring tiles of the
test set never sit in the training set.

Progress goes to MetaMonitor (https://github.com/YannChemin/MetaMonitor),
slot ``geovision-hyper-heldout``; hscl reports its own slots per run.

Usage::

    python bench/hypersigma_heldout.py run   [--win 640] [--out DIR]
    python bench/hypersigma_heldout.py score [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BLOCK = (4002, 2350, 7740, 5041)  # x0, y0, x1, y1 of the labelled block in full-map pixels
TILE = 64
# The site's own names are settings, not code: GRASS project, cube and cache folder.
LOCATION = os.environ.get("HELDOUT_GRASS_LOCATION", "expeSiteAlpha_drone")
CUBE = os.environ.get("HELDOUT_GRASS_MAP", "mosaic_final")
CACHE = Path(os.environ.get("HELDOUT_CACHE", Path.home() / ".cache" / "hscl_expeSiteAlpha"))
LABELS = CACHE / "cls_final.tif"
OUT = CACHE / "heldout"
SLOT = "geovision-hyper-heldout"


def publish(done: int, total: int, detail: str, state: str = "running") -> None:
    """Best-effort MetaMonitor slot (https://github.com/YannChemin/MetaMonitor)."""
    spool = Path(
        os.environ.get("METAMONITOR_SPOOL")
        or f"{os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')}/metamonitor/slots"
    )
    try:
        spool.mkdir(parents=True, exist_ok=True)
        tmp = spool / f".{SLOT}"
        doc = {
            "name": "HyperSIGMA held-out (expeSiteAlpha)",
            "percent": 100.0 * done / max(total, 1),
            "detail": detail,
            "state": state,
            "pid": os.getpid(),
        }
        tmp.write_text(json.dumps(doc))
        tmp.rename(spool / SLOT)
    except OSError:
        pass


def windows(size: int) -> list[tuple[int, int, int, int]]:
    """Windows covering the block, trimmed to whole tiles."""
    out = []
    x0, y0, x1, y1 = BLOCK
    for y in range(y0, y1, size):
        h = min(size, y1 - y) // TILE * TILE
        for x in range(x0, x1, size):
            w = min(size, x1 - x) // TILE * TILE
            if w and h:
                out.append((x, y, w, h))
    return out


def power() -> str:
    try:
        r = subprocess.run(["upower", "-d"], capture_output=True, text=True, timeout=10, check=False)
        online = [ln.split()[-1] for ln in r.stdout.splitlines() if ln.strip().startswith("online:")]
        prof = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True, timeout=10, check=False).stdout.strip()
        return f"ac={online[0] if online else '?'} profile={prof or '?'}"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def run(size: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    wins = windows(size)
    log = out / "runs.jsonl"
    done = {json.loads(ln)["win"].__str__() for ln in log.read_text().splitlines()} if log.is_file() else set()
    print(f"{len(wins)} windows of up to {size} px; power {power()}", flush=True)
    for i, win in enumerate(wins):
        if str(list(win)) in done:
            continue
        stem = f"w{win[0]}_{win[1]}"
        publish(i, len(wins), f"window {i + 1}/{len(wins)} {stem}")
        cmd = [
            "/usr/bin/time", "-f", "maxrss_kb %M", "hscl", "features",
            "--grass-map", CUBE, "--grass-location", LOCATION,
            "--grass-gisdbase", str(Path.home() / "grassdata"),
            "--bands", "window:400-1390", "--win", *map(str, win),
            "--quiet", "--json", str(out / stem),
        ]  # fmt: skip
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall = time.time() - t
        if r.returncode != 0:
            publish(i, len(wins), f"{stem}: {r.stderr.strip()[-200:]}", "failed")
            sys.exit(f"{stem}: {r.stderr.strip()}")
        doc = next(json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{"))
        rss = int(r.stderr.split("maxrss_kb")[-1].split()[0])
        for suffix in (".dense.tif", ".spat_tokens.npy", ".spec_tokens.npy"):
            (out / f"{stem}{suffix}").unlink(missing_ok=True)  # Only the fused per-tile features are kept.
        rec = {
            "win": list(win),
            "stem": stem,
            "ntiles": doc["ntiles"],
            "elapsed_s": doc["elapsed_s"],
            "wall_s": round(wall, 1),
            "maxrss_gb": round(rss / 2**20, 2),
            "power": power(),
        }
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{i + 1}/{len(wins)} {stem} {doc['ntiles']} tiles {wall:.0f} s {rss / 2**20:.1f} GB", flush=True)
    publish(len(wins), len(wins), "features done", "done")


def tile_labels(win: list[int], index: dict, lab: np.ndarray) -> np.ndarray:
    """Majority cls_final class per tile (0 when under half the tile is labelled)."""
    x, y = win[0], win[1]
    out = np.zeros(len(index["tiles"]), np.int16)
    for k, t in enumerate(index["tiles"]):
        a = lab[y + t["y0"] : y + t["y0"] + TILE, x + t["x0"] : x + t["x0"] + TILE].ravel()
        a = a[(a > 0) & (a < 255)]
        if a.size >= TILE * TILE // 2:
            out[k] = np.bincount(a).argmax()
    return out


def ridge_fit(x: np.ndarray, y: np.ndarray, classes: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    z = np.hstack([z, np.ones((len(z), 1))])
    t = (y[:, None] == classes[None, :]).astype(np.float64)
    w = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ t)
    return w, mu, sd


def ridge_predict(model, x: np.ndarray, classes: np.ndarray) -> np.ndarray:
    w, mu, sd = model
    z = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
    return classes[(z @ w).argmax(1)]


def knn_predict(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, k: int = 5) -> np.ndarray:
    a = xtr / np.linalg.norm(xtr, axis=1, keepdims=True)
    b = xte / np.linalg.norm(xte, axis=1, keepdims=True)
    nn = np.argsort(-(b @ a.T), axis=1)[:, :k]
    return np.array([np.bincount(ytr[r]).argmax() for r in nn])


def score(out: Path) -> dict:
    from osgeo import gdal

    gdal.UseExceptions()
    lab = gdal.Open(str(LABELS)).ReadAsArray()
    recs = [json.loads(ln) for ln in (out / "runs.jsonl").read_text().splitlines()]
    feats, ys, groups, cols = [], [], [], []
    for g, rec in enumerate(recs):
        index = json.loads((out / f"{rec['stem']}.index.json").read_text())
        f = np.load(out / f"{rec['stem']}.fused.npy").astype(np.float64)
        y = tile_labels(rec["win"], index, lab)
        keep = y > 0
        feats.append(f[keep])
        ys.append(y[keep])
        groups.append(np.full(keep.sum(), g))
        cols.append(np.full(keep.sum(), (rec["win"][0] - BLOCK[0]) // 640))
    x, y, grp, col = np.vstack(feats), np.concatenate(ys), np.concatenate(groups), np.concatenate(cols)
    classes = np.unique(y)
    res = {"tiles": int(len(y)), "windows": len(recs), "per_class_tiles": {int(c): int((y == c).sum()) for c in classes}}

    def evaluate(split: np.ndarray, name: str) -> None:
        for method in ("ridge", "knn5"):
            pred = np.zeros_like(y)
            for g in np.unique(split):
                te = split == g
                if method == "ridge":
                    pred[te] = ridge_predict(ridge_fit(x[~te], y[~te], classes, 10.0), x[te], classes)
                else:
                    pred[te] = knn_predict(x[~te], y[~te], x[te])
            pc = {int(c): round(float((pred[y == c] == c).mean()), 3) for c in classes}
            res[f"{name}_{method}"] = {
                "agreement": round(float((pred == y).mean()), 4),
                "per_class_recall": pc,
                "balanced": round(float(np.mean(list(pc.values()))), 4),
                "confusion": {
                    int(c): {int(k): int(v) for k, v in zip(*np.unique(pred[y == c], return_counts=True), strict=True)}
                    for c in classes
                },
            }

    model = ridge_fit(x, y, classes, 10.0)
    res["in_sample_ridge"] = round(float((ridge_predict(model, x, classes) == y).mean()), 4)
    evaluate(grp, "leave_one_window_out")
    evaluate(col, "leave_one_column_out")
    major = np.bincount(y).argmax()
    res["majority_baseline"] = {"class": int(major), "agreement": round(float((y == major).mean()), 4)}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("run", "score"))
    ap.add_argument("--win", type=int, default=640)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.step == "run":
        run(a.win, a.out)
    else:
        print(json.dumps(score(a.out), indent=1))


if __name__ == "__main__":
    main()
