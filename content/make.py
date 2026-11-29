"""Make Instagram content from Sprott attractors (CLI over content.produce).

    poetry run python -m content.make still JESDOXQTHQCP [--format post|portrait|square]
    poetry run python -m content.make name Amir
    poetry run python -m content.make poster JESDOXQTHQCP --size 16x20 --dpi 300

    poetry run python -m content.make morph JESDOXQTHQCP --auto 4
    poetry run python -m content.make duet Amir Sara
    poetry run python -m content.make butterfly JESDOXQTHQCP
    poetry run python -m content.make search --seed 3
    poetry run python -m content.make sweep JESDOXQTHQCP [--position 8]
    poetry run python -m content.make buildup JESDOXQTHQCP

    poetry run python -m content.make mutations JESDOXQTHQCP
    poetry run python -m content.make anatomy JESDOXQTHQCP
    poetry run python -m content.make palettes JESDOXQTHQCP
    poetry run python -m content.make daily --days 7

    poetry run python -m content.make describe JESDOXQTHQCP
    poetry run python -m content.make validate content/out/<folder>
    poetry run python -m content.make formats

Each product lands in its own folder under content/out/ with caption.txt and
meta.json, and is validated against Instagram's specs before the command ends.
Add --quality draft for a fast, low-density preview.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from content import formats as FM
from content import produce as P
from content import render as R


def _log(msg: str) -> None:
    print(msg, flush=True)


def _report(product: P.Product, t0: float) -> None:
    print(f"\n{product.kind}: {product.folder}  ({time.time() - t0:.0f}s)")
    for f in product.files:
        print(f"  {f}")
    if product.problems:
        print("VALIDATION PROBLEMS:")
        for p in product.problems:
            print(f"  - {p}")
    else:
        print("  validated: sizes, ratios and encoding match Instagram specs")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="content.make", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def opts(sp, fmt: bool = True, palette: str = "ember"):
        if fmt:
            sp.add_argument("--format", choices=FM.IMAGE_FORMATS, default="post")
        sp.add_argument("--palette", choices=list(R.PALETTES), default=palette)
        sp.add_argument("--quality", choices=list(P.QUALITY), default="final")

    sp = sub.add_parser("still", help="one image of a code")
    sp.add_argument("code")
    sp.add_argument("--rotate", action="store_true")
    sp.add_argument("--bare", action="store_true", help="art only, no text")
    sp.add_argument("--headline")
    opts(sp)

    sp = sub.add_parser("name", help="a name as its nearest strange attractor")
    sp.add_argument("name")
    opts(sp, palette="ice")

    sp = sub.add_parser("poster", help="print-resolution PNG")
    sp.add_argument("code")
    sp.add_argument("--size", default="16x20", help="inches, WxH")
    sp.add_argument("--dpi", type=int, default=300)
    sp.add_argument("--no-code", action="store_true")
    opts(sp, fmt=False)

    sp = sub.add_parser("morph", help="reel morphing between attractors")
    sp.add_argument("codes", nargs="+")
    sp.add_argument("--auto", type=int, default=0, metavar="N")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--hold", type=float, default=1.2)
    sp.add_argument("--move", type=float, default=3.0)
    sp.add_argument("--no-loop", action="store_true")
    sp.add_argument("--allow-windows", action="store_true")
    opts(sp, fmt=False)

    sp = sub.add_parser("duet", help="reel morphing between two names")
    sp.add_argument("name_a")
    sp.add_argument("name_b")
    sp.add_argument("--seed", type=int, default=0)
    opts(sp, fmt=False)

    sp = sub.add_parser("butterfly", help="reel: two points 0.000001 apart")
    sp.add_argument("code")
    opts(sp, fmt=False)

    sp = sub.add_parser("search", help="reel: random codes until chaos")
    sp.add_argument("--seed", type=int, default=0)
    opts(sp, fmt=False)

    sp = sub.add_parser("sweep", help="reel: one knob from order to chaos")
    sp.add_argument("code")
    sp.add_argument("--position", type=int, choices=range(1, 13), metavar="1-12")
    sp.add_argument("--seconds", type=float, default=12.0)
    opts(sp, fmt=False)

    sp = sub.add_parser("buildup", help="reel: point by point")
    sp.add_argument("code")
    sp.add_argument("--seconds", type=float, default=13.0)
    opts(sp, fmt=False)

    for name, hlp in (("mutations", "carousel: one-letter neighbours"),
                      ("anatomy", "carousel: how a code becomes a shape"),
                      ("palettes", "carousel: one attractor, every palette")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("code")
        opts(sp)

    sp = sub.add_parser("daily", help="batch of attractor-of-the-day posts")
    sp.add_argument("--days", type=int, default=7)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--format", choices=FM.IMAGE_FORMATS, default="post")
    sp.add_argument("--quality", choices=list(P.QUALITY), default="final")

    sp = sub.add_parser("describe", help="L, F, fate and equations of a code")
    sp.add_argument("code")
    sp = sub.add_parser("validate", help="check a product folder against Instagram specs")
    sp.add_argument("folder", type=Path)
    sub.add_parser("formats", help="list output formats")

    a = ap.parse_args(argv)
    t0 = time.time()
    common = {"quality": getattr(a, "quality", "final"), "log": _log}

    if a.cmd == "describe":
        print(json.dumps(P.describe(a.code), indent=2, ensure_ascii=False))
        return 0
    if a.cmd == "formats":
        for f in FM.describe():
            print(f"{f['name']:9} {f['width']}x{f['height']}  {f['ratio']:5}  {f['note']}")
        return 0
    if a.cmd == "validate":
        problems = FM.validate_product(a.folder)
        print("\n".join(problems) if problems else "ok")
        return 1 if problems else 0

    if a.cmd == "still":
        prod = P.still(a.code, a.format, a.palette, a.rotate, a.bare, a.headline, **common)
    elif a.cmd == "name":
        prod = P.name_post(a.name, a.format, a.palette, **common)
    elif a.cmd == "poster":
        w, h = (float(v) for v in a.size.lower().split("x"))
        prod = P.poster(a.code, w, h, a.dpi, a.palette, not a.no_code, **common)
    elif a.cmd == "morph":
        prod = P.morph(a.codes, a.auto, a.seed, a.hold, a.move, not a.no_loop, a.palette,
                       allow_windows=a.allow_windows, **common)
    elif a.cmd == "duet":
        prod = P.duet(a.name_a, a.name_b, a.palette, a.seed, **common)
    elif a.cmd == "butterfly":
        prod = P.butterfly(a.code, a.palette, **common)
    elif a.cmd == "search":
        prod = P.search_reel(a.seed, a.palette, **common)
    elif a.cmd == "sweep":
        prod = P.sweep(a.code, a.position, a.seconds, a.palette, **common)
    elif a.cmd == "buildup":
        prod = P.buildup(a.code, a.seconds, a.palette, **common)
    elif a.cmd == "mutations":
        prod = P.mutation_carousel(a.code, a.format, a.palette, **common)
    elif a.cmd == "anatomy":
        prod = P.anatomy_carousel(a.code, a.format, a.palette, **common)
    elif a.cmd == "palettes":
        prod = P.palette_carousel(a.code, a.format, **common)
    elif a.cmd == "daily":
        prod = P.daily_batch(a.days, a.format, a.seed, **common)
    else:  # pragma: no cover
        ap.error(a.cmd)
    _report(prod, t0)
    return 1 if prod.problems else 0


if __name__ == "__main__":
    sys.exit(main())
