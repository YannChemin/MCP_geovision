"""Command line: the same analyses as the MCP server, for scripts and testing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="geovision", description="Offline understanding of Earth imagery.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="Full report on a file.")
    a.add_argument("path")
    a.add_argument("--json", action="store_true")
    a.add_argument("--deep", action="store_true")
    v = sub.add_parser("view", help="Render a preview PNG.")
    v.add_argument("path")
    v.add_argument("-o", "--output", required=True)
    v.add_argument("--style", default="auto")
    p = sub.add_parser("place", help="Name a point.")
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    c = sub.add_parser("catalog", help="Build or refresh the local data catalogue.")
    c.add_argument("--max-seconds", type=float, default=36000)
    c.add_argument("roots", nargs="*")
    f = sub.add_parser("photos", help="Build or refresh the CLIP index of the local photos (find_photos).")
    f.add_argument("--max-seconds", type=float, default=36000)
    f.add_argument("roots", nargs="*")
    g = sub.add_parser("geonames", help="Index the GeoNames allCountries dump once (a few minutes).")
    g.add_argument("--force", action="store_true", help="Rebuild even if the index is current.")
    g.add_argument("--names", action="store_true", help="Also index all names and alternate names, for sign matching.")
    m = sub.add_parser("match", help="Find GeoNames places named in a text.")
    m.add_argument("text")
    m.add_argument("--lat", type=float)
    m.add_argument("--lon", type=float)
    r = sub.add_parser("register", help="Add the MCP server to every installed LLM client (Claude, Cursor, VS Code, ...).")
    r.add_argument("--dry-run", action="store_true", help="Show what would change, write nothing.")
    r.add_argument("--uninstall", action="store_true", help="Remove the entries instead.")
    r.add_argument("--only", nargs="*", help="Limit to clients whose name contains one of these words.")
    r.add_argument("--name", default="geovision", help="Server name in the client configs.")
    r.add_argument(
        "--text-only",
        action="store_true",
        help="Set GEOVISION_TEXT_ONLY=1: view_image answers in words (for clients whose model cannot see images).",
    )
    sub.add_parser("capabilities", help="What is installed.")
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        from .report import analyse, to_markdown

        rep = analyse(args.path, deep=args.deep)
        print(json.dumps(rep, indent=1, default=str) if args.json else to_markdown(rep))
    elif args.cmd == "view":
        from .meta import read_metadata
        from .render import render
        from .sniff import LIDAR_EXT, sniff

        path = Path(args.path)
        meta = {} if path.suffix.lower() in LIDAR_EXT else read_metadata(path)
        png, cap = render(path, sniff(path, meta)["modality"], args.style)
        Path(args.output).write_bytes(png)
        print(cap)
    elif args.cmd == "place":
        from .places import name_place

        print(json.dumps(name_place(args.lat, args.lon), indent=1, default=str, ensure_ascii=False))
    elif args.cmd == "catalog":
        from .catalog import build

        print(json.dumps(build(args.roots or None, args.max_seconds), indent=1))
    elif args.cmd == "photos":
        from .photosearch import build

        print(json.dumps(build(args.roots or None, args.max_seconds), indent=1))
    elif args.cmd == "geonames":
        from .geonames import build

        print(json.dumps(build(args.force), indent=1))
        if args.names:
            from .geonames_names import build as build_names

            print(json.dumps(build_names(args.force), indent=1))
    elif args.cmd == "match":
        from .geonames_names import match_text

        print(json.dumps(match_text(args.text, args.lat, args.lon), indent=1, ensure_ascii=False))
    elif args.cmd == "register":
        from .clients import format_rows, register

        env = {"GEOVISION_TEXT_ONLY": "1"} if args.text_only else None
        print(format_rows(register(args.name, args.uninstall, args.dry_run, args.only, env), args.dry_run))
    elif args.cmd == "capabilities":
        from .mcp_server import capabilities

        print(capabilities())
    return 0


if __name__ == "__main__":
    sys.exit(main())
