"""geovision: offline understanding of Earth imagery for LLM agents.

The package never downloads anything. It reads the files it is given, uses
the local reference data and models it finds, and tells the calling LLM which
external queries (OSM, Wikidata, news, thematic maps) would add context.
"""

import os

# Model libraries (transformers, huggingface_hub, torch.hub) must never reach
# the network from inside this package: missing weights are reported, not
# fetched.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

__version__ = "0.1.0"
