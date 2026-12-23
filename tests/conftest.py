# SPDX-License-Identifier: Unlicense
"""Run the whole suite with PyTorch and its model libraries unimportable.

geovision's run time must not need PyTorch (TODO item 19): every model runs
through a standalone OpenCL tool. A ``None`` entry in ``sys.modules`` makes
``import torch`` raise ImportError and ``importlib.util.find_spec("torch")``
return None, so the code takes its "not installed" path. The functions still
allowed to import these modules are listed in ``TORCH_PATHS`` and checked by
``test_no_pytorch_at_run_time``.
"""

from __future__ import annotations

import sys

BLOCKED = ("torch", "torchvision", "transformers", "ultralytics", "kornia", "romatch", "geoclip")

# The PyTorch code paths that remain until their OpenCL tools are packaged:
# none — every geovision model runs through a packaged OpenCL tool (clipcl,
# matchcl, ...). Item 19 is done; test_no_pytorch_at_run_time keeps the set
# empty.
TORCH_PATHS: set[str] = set()

for _name in BLOCKED:
    if _name not in sys.modules:
        sys.modules[_name] = None
