"""Local stand-ins for the ThinkGeo tools, for the end-to-end mode.

The authors serve these through AgentLego with PyTorch/CUDA models (GLIP,
LLaVA, TEOChat, SAM, EasyOCR) and Google. Here every tool runs on this
machine, offline, through what geovision itself uses:

| Tool | Here |
|---|---|
| TextToBbox, CountGivenObject, SegmentObjectPixels | sam3cl text prompts (OpenCL) |
| ObjectDetection | yolocl, DOTA oriented-box model (OpenCL) |
| ImageDescription, RegionAttributeDescription, ChangeDetection | a local vision-language model (ollama or llama-server) |
| OCR | Debian tesseract 5 |
| Calculator | Python expression with ``math``, no builtins |
| Solver, Plot | the agent's Python in a subprocess (sympy, matplotlib), time-limited |
| DrawBox, AddText | Pillow |
| GoogleSearch | offline: GeoNames from ~/GISDATA when the query names a place; no web |

Outputs follow the formats of the benchmark's gold observations, for
example ``(x1, y1, x2, y2), score 93`` for boxes.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import ast
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# The tools call geovision's own helpers (yolocl models, GeoNames index) from
# this repository's src/, whatever interpreter runs the benchmark.
_SRC = Path(__file__).resolve().parents[2] / "src"
if (_SRC / "geovision").is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

BOX_RE = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?")


class ToolError(Exception):
    pass


def parse_box(text) -> tuple[int, int, int, int]:
    if isinstance(text, (list, tuple)) and len(text) == 4:
        return tuple(int(round(float(v))) for v in text)
    m = BOX_RE.search(str(text))
    if not m:
        raise ToolError(f"bbox not understood: {text!r} (expected (x1, y1, x2, y2))")
    x1, y1, x2, y2 = (int(round(float(v))) for v in m.groups())
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


class Tools:
    """The tool set of one run. ``root`` resolves the benchmark's relative paths."""

    def __init__(self, root: Path, work: Path, vlm=None, sam_device: str | None = None, sam_threshold: float = 0.2):
        self.root, self.work, self.vlm = root, work, vlm
        self.sam_device, self.sam_threshold = sam_device, sam_threshold
        self.work.mkdir(parents=True, exist_ok=True)
        self._sam_ctx = None
        self._sam = {}  # prompt -> loaded model (one kept: each holds the whole network).
        self._yolo = None
        self.sam_load_s = 0.0

    # Helpers.

    def path(self, p) -> Path:
        q = Path(str(p))
        for cand in (q, self.root / q, self.work / q.name):
            if cand.is_file():
                return cand
        raise ToolError(f"file not found: {p}")

    def _out(self, stem: str, suffix: str = ".png") -> Path:
        fd, name = tempfile.mkstemp(prefix=stem + "_", suffix=suffix, dir=self.work)
        os.close(fd)
        return Path(name)

    def _sam_model(self, prompt: str):
        import time

        import sam3cl

        if prompt in self._sam:
            return self._sam[prompt]
        for m in self._sam.values():
            m.close()
        self._sam.clear()
        if self._sam_ctx is None:
            self._sam_ctx = sam3cl.Context(device=self.sam_device) if self.sam_device else sam3cl.Context()
        t0 = time.monotonic()
        self._sam[prompt] = sam3cl.Model(self._sam_ctx, prompts=[prompt])
        self.sam_load_s += time.monotonic() - t0
        return self._sam[prompt]

    def _sam_objects(self, image: Path, prompt: str, crop: tuple | None = None) -> list[dict]:
        """Instances of a text prompt: [{box (image pixels), score, pixels}], best first."""
        prompt = re.sub(r"[^A-Za-z0-9 ,'-]", " ", str(prompt)).strip() or "object"
        arr = np.asarray(Image.open(image).convert("RGB"))
        x0 = y0 = 0
        if crop:
            x1, y1, x2, y2 = crop
            x0, y0 = max(0, x1), max(0, y1)
            arr = arr[y0 : max(y0 + 1, y2), x0 : max(x0 + 1, x2)]
        res = self._sam_model(prompt).predict(np.ascontiguousarray(arr), text_thresh=self.sam_threshold)
        out = []
        for m in res.masks:
            bx = [float(v) for v in m["box"]]
            out.append(
                {"box": (bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0), "score": float(m["score"]), "pixels": int(m["area_px"])}
            )
        res.close()
        out.sort(key=lambda o: -o["score"])
        return out

    # Tools.

    def Calculator(self, expression: str) -> str:
        names = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        names.update(abs=abs, round=round, min=min, max=max, sum=sum, pow=pow, int=int, float=float, len=len)
        tree = ast.parse(str(expression), mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Attribute, ast.Lambda, ast.Import, ast.ImportFrom)) and not (
                isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math"
            ):
                raise ToolError("only arithmetic and math functions are allowed")
        names["math"] = math
        v = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, names)
        return str(v)

    def _python(self, code: str, plot: bool) -> str:
        """Run the agent's ``solution()`` in a separate, time- and memory-limited process.

        A Markdown fence around the code is removed first, as the benchmark's
        own PythonInterpreter and Plot tools do.
        """
        code = str(code)
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0]
        elif "```" in code:
            code = code.split("```")[1].split("```")[0]
        out = self._out("plot") if plot else None
        runner = (
            "import sys\n"
            + ("import matplotlib\nmatplotlib.use('Agg')\n" if plot else "")
            + "ns = {}\nexec(open(sys.argv[1]).read(), ns)\nr = ns['solution']()\n"
            + ("r.savefig(sys.argv[2], dpi=100)\nprint(sys.argv[2])\n" if plot else "print(r)\n")
        )
        with tempfile.TemporaryDirectory(dir=self.work) as d:
            src = Path(d) / "agent_code.py"
            src.write_text(str(code))
            drv = Path(d) / "driver.py"
            drv.write_text(runner)

            def limits():
                resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
                resource.setrlimit(resource.RLIMIT_CPU, (60, 60))

            args = [sys.executable, "-I", str(drv), str(src)] + ([str(out)] if out else [])
            r = subprocess.run(args, capture_output=True, text=True, timeout=90, cwd=d, preexec_fn=limits, check=False)
        if r.returncode != 0:
            raise ToolError((r.stderr.strip().splitlines() or ["failed"])[-1][:300])
        return r.stdout.strip()[-2000:]

    def Solver(self, command: str) -> str:
        return self._python(command, plot=False)

    def Plot(self, command: str) -> str:
        return self._python(command, plot=True)

    def TextToBbox(self, image, text: str, top1: bool = True) -> str:
        objs = self._sam_objects(self.path(image), text)
        if not objs:
            return "No object found."
        if top1 in (True, "true", "True", 1):
            objs = objs[:1]
        return "; ".join(
            f"({', '.join(str(int(round(v))) for v in o['box'])}), score {int(round(100 * o['score']))}" for o in objs
        )

    def CountGivenObject(self, image, text: str, bbox=None) -> str:
        crop = parse_box(bbox) if bbox else None
        return str(len(self._sam_objects(self.path(image), text, crop)))

    def SegmentObjectPixels(self, image, text: str, flag: bool = True) -> str:
        return str(sum(o["pixels"] for o in self._sam_objects(self.path(image), text)))

    def ObjectDetection(self, image) -> str:
        import yolocl

        if self._yolo is None:
            from geovision import describe

            models = describe._yolocl_models("obb")  # The DOTA overhead models geovision itself uses.
            if not models:
                raise ToolError("no yolocl OBB model installed")
            self._yolo = yolocl.Model(yolocl.Context(), str(models[0]))
        res = self._yolo.predict(str(self.path(image)), conf=0.3)
        items = [
            f"{o['name']} ({', '.join(str(int(round(v))) for v in o['box'])}), score {int(round(100 * o['score']))}"
            for o in res.objects
        ]
        res.close()
        return "; ".join(items) or "No object found."

    def _vlm(self, text: str, images: list[Path]) -> str:
        if self.vlm is None:
            raise ToolError("no vision-language model configured")
        return self.vlm.ask_images(text, images).strip()

    def ImageDescription(self, image) -> str:
        return self._vlm("Describe this remote sensing image briefly.", [self.path(image)])

    def RegionAttributeDescription(self, image, bbox, attribute: str) -> str:
        p = self.path(image)
        x1, y1, x2, y2 = parse_box(bbox)
        with Image.open(p) as im:
            pad = max(8, (x2 - x1 + y2 - y1) // 8)
            crop = im.convert("RGB").crop((max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad)))
        q = self._out("region", ".jpg")
        crop.save(q, quality=95)
        try:
            return self._vlm(
                f"This is a crop of a remote sensing image. Describe the {attribute} of the object in it, briefly.", [q]
            )
        finally:
            q.unlink(missing_ok=True)

    def ChangeDetection(self, text: str, pre_image, post_image=None) -> str:
        imgs = [self.path(pre_image)] + ([self.path(post_image)] if post_image else [])
        return self._vlm(f"The first image is before the event, the second after. {text}", imgs)

    def OCR(self, image) -> str:
        r = subprocess.run(
            ["tesseract", str(self.path(image)), "-", "--psm", "11", "tsv"], capture_output=True, text=True, check=False
        )
        words = []
        for line in r.stdout.splitlines()[1:]:
            f = line.split("\t")
            if len(f) == 12 and len(re.sub(r"\W", "", f[11])) >= 2 and float(f[10]) > 60:
                x, y, w, h = map(int, f[6:10])
                words.append(f"({x}, {y}, {x + w}, {y + h}) {f[11].strip()}")
        return "\n".join(words) or "No text found."

    def DrawBox(self, image, bbox, annotation: str | None = None) -> str:
        with Image.open(self.path(image)) as im:
            im = im.convert("RGB")
            d = ImageDraw.Draw(im)
            box = parse_box(bbox)
            d.rectangle(box, outline=(255, 0, 0), width=3)
            if annotation:
                d.text((box[0], max(0, box[1] - 12)), str(annotation), fill=(255, 0, 0))
            out = self._out("drawbox")
            im.save(out)
        return str(out)

    def AddText(self, image, text: str, position, color: str = "red") -> str:
        with Image.open(self.path(image)) as im:
            im = im.convert("RGB")
            pos = str(position)
            nums = re.findall(r"-?\d+(?:\.\d+)?", pos)
            if len(nums) >= 2:
                xy = (float(nums[0]), float(nums[1]))
            else:
                h, w = im.height, im.width
                v = 0.1 if "t" in pos[:1] else 0.9 if "b" in pos[:1] else 0.5
                u = 0.1 if pos.endswith("l") else 0.9 if pos.endswith("r") else 0.5
                xy = (u * w, v * h)
            ImageDraw.Draw(im).text(xy, str(text), fill=str(color) or "red")
            out = self._out("addtext")
            im.save(out)
        return str(out)

    def GoogleSearch(self, query: str, k: int = 3) -> str:
        """Offline: no web. Place names in the query are looked up in GeoNames."""
        hits = []
        try:
            import sqlite3

            from geovision import geonames

            # Only capitalised words can name a place: matching every word
            # turned "flooded house" into House, New Mexico, and the agent
            # kept searching. A capital on the first word alone is grammar,
            # not a name, unless the query is that one word or the next word
            # is capitalised too ("Santa Rosa wildfire"). The longest
            # name found wins, so "Santa Rosa" is not answered with Rosa.
            words = re.findall(r"[A-Za-z][A-Za-z'.-]+", str(query))
            caps = [w[0].isupper() for w in words]
            proper = [c and (i > 0 or len(words) == 1 or caps[1]) for i, c in enumerate(caps)]
            db = None
            for n in (3, 2, 1):
                grams = {" ".join(words[i : i + n]).title() for i in range(len(words) - n + 1) if all(proper[i : i + n])}
                grams = [g for g in grams if len(g) > 3]
                if not grams:
                    continue
                db = db or sqlite3.connect(f"file:{geonames.index_path()}?mode=ro", uri=True)
                q = f"SELECT name, fclass, fcode, cc, admin1, lat, lon, pop FROM g WHERE name IN ({','.join('?' * len(grams))}) ORDER BY pop DESC LIMIT ?"
                for name, fc, fcode, cc, a1, lat, lon, pop in db.execute(q, (*grams, int(k))):
                    hits.append(
                        f"{name} ({geonames.feature_label(fc, fcode)}, {cc} {a1}), {lat:.4f}, {lon:.4f}, population {pop or 0}"
                    )
                if hits:
                    break
            if db is not None:
                db.close()
        except sqlite3.Error:  # No GeoNames index yet: answer as a miss.
            hits = []
        if hits:
            return "\n".join(f"{i + 1} - {h}" for i, h in enumerate(hits))
        return "No local result: this assistant works offline (no web search); only GeoNames place names are available."

    def call(self, name: str, arguments: dict) -> str:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or not callable(fn):
            raise ToolError(f"tool {name} is not available")
        try:
            return fn(**arguments)
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}") from e
