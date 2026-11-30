"""Check any .bbmodel for ModelEngine 4 problems, from the command line.

    pelamodeleitor-check model.bbmodel                  # MEG4 rules + z-fighting report
    pelamodeleitor-check model.bbmodel --fix fixed.bbmodel
    pelamodeleitor-check model.bbmodel --overlaps       # limbs going through the body in the animations
    pelamodeleitor-check model.bbmodel --preview out/   # views + animation sheets with the model's textures

(``python -m pelamodeleitor.check`` works too.) Exit code 0 = no problems found.
"""
import argparse
import os
import sys
import time

from .bbio import load_bbmodel, save_bbmodel
from .core import Bone, check_model, fix_zfight, zfight


def _bones(m):
    out = []
    def rec(b):
        for ch in b.children:
            if isinstance(ch, Bone): out.append(ch); rec(ch)
    rec(m.root)
    return out


def _center(m):
    import numpy as np
    if not m.cubes: return (0, 0, 0), 10
    lo = np.min([c.frm for c in m.cubes], axis=0); hi = np.max([c.to for c in m.cubes], axis=0)
    return tuple((lo + hi) / 2), float(max(hi - lo))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pelamodeleitor-check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help=".bbmodel file")
    ap.add_argument("--fix", metavar="OUT", help="write a copy with z-fighting faces pushed apart")
    ap.add_argument("--gap", type=float, default=0.06, help="separation used by --fix (default 0.06)")
    ap.add_argument("--overlaps", action="store_true", help="check every animation for parts going through each other")
    ap.add_argument("--anim", action="append", help="only this animation for --overlaps / --preview (repeatable)")
    ap.add_argument("--dt", type=float, default=0.1, help="time step for --overlaps (s)")
    ap.add_argument("--threshold", type=float, default=0.5, help="overlap depth to report (model pixels)")
    ap.add_argument("--min-size", type=float, default=1.0, help="ignore cubes smaller than this in --overlaps")
    ap.add_argument("--preview", metavar="DIR", help="write preview sheets (views and animation frames)")
    ap.add_argument("--max", type=int, default=20, help="max lines per list")
    a = ap.parse_args(argv)

    t0 = time.time()
    m = load_bbmodel(a.model)
    bones = _bones(m)
    print("%s: %d bones, %d cubes, %d animations" % (os.path.basename(a.model), len(bones), len(m.cubes), len(m.anims)))
    for n in m.notes: print("  note:", n)
    problems = 0

    dup, bad = check_model(m)
    dup = [d for d in dup if d]
    print("\nMEG4 rules")
    if not dup and not bad: print("  ok: unique bone names, cube rotations on one axis in 22.5 steps within +-45")
    for d in dup: print("  duplicated bone name:", d)
    for name, r in bad[:a.max]: print("  cube %r rotation %s: MEG4 needs one axis, a multiple of 22.5 within +-45" % (name, r))
    if len(bad) > a.max: print("  ... and %d more" % (len(bad) - a.max))
    problems += len(dup) + len(bad)

    print("\nZ-fighting (coplanar overlapping faces that flicker in game)")
    hits = zfight(m)
    if not hits: print("  ok: none")
    for ci, fi, cj, fj, area, dist in hits[:a.max]:
        print("  %s.%s  <->  %s.%s   area %.2f, %.3f apart" % (ci.name, fi, cj.name, fj, area, dist))
    if len(hits) > a.max: print("  ... and %d more" % (len(hits) - a.max))
    problems += len(hits)
    if a.fix:
        if hits:
            moved, left = fix_zfight(m, gap=a.gap)
            print("  fix: moved %d faces, %d pairs left" % (moved, len(left)))
        save_bbmodel(m, a.fix)
        print("  wrote %s (%d cubes changed, everything else untouched)" % (a.fix, m.saved_changes))

    if a.overlaps:
        from .ik import check_anim_overlaps
        print("\nOverlaps in animations (parts of different bones sinking into each other; joints and rest-pose contacts ignored)")
        ov = []
        for an in ([x for x in a.anim] if a.anim else [None]):
            ov += check_anim_overlaps(m, an, dt=a.dt, threshold=a.threshold, min_size=a.min_size)
        ov.sort(key=lambda x: -x[2])
        worst = {}                                 # per bone pair: deepest hit and the animations it shows up in
        for an, t, d, x, y in ov:
            k = tuple(sorted((x.split("/")[0], y.split("/")[0])))
            w = worst.setdefault(k, [d, an, t, x, y, set()])
            w[5].add(an)
        if not worst: print("  ok: none above %.2f px" % a.threshold)
        for (bx, by), (d, an, t, x, y, ans) in list(worst.items())[:a.max]:
            more = sorted(ans - {an})
            print("  %s <-> %s: %.2f px deep (%s at %.2fs: %s / %s)%s" % (bx, by, d, an, t, x, y,
                  ("; also in " + ", ".join(more[:6]) + (" ..." if len(more) > 6 else "")) if more else ""))
        if len(worst) > a.max: print("  ... and %d more bone pairs" % (len(worst) - a.max))
        problems += len(worst)

    if a.preview:
        from .preview import preview_sheets
        ctr, size = _center(m)
        scale = 340.0 / max(size, 1.0)
        shots = []
        for an in ([x for x in m.anims if x["name"] in a.anim] if a.anim else m.anims[:3]):
            L = an["length"] or 1.0
            shots += [(an["name"], round(L * k / 3, 2)) for k in range(4)]
        p1, p2 = preview_sheets(m, a.preview, name=os.path.splitext(os.path.basename(a.model))[0], shots=shots, cols=4,
                                floor=False, scale=scale, size=(380, 420), center=ctr)
        print("\nPreview:", p1, p2 or "")

    print("\n%s in %.1fs" % ("no problems" if not problems else "%d problem(s)" % problems, time.time() - t0))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
