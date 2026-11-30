"""Validate block ids (with block-state properties) against the list of Minecraft 1.21.1 blocks.

``data/blocks_1_21_1.json`` maps every block id to its properties and allowed values, as dumped from a
1.21.1 server. Use it before exporting a structure so a typo never reaches the game.
"""
import json
import os
import sys

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "blocks_1_21_1.json")
_B = None

__all__ = ["blocks", "problem", "check_palette"]


def blocks():
    """{block_id: {property: [values]}} for Minecraft 1.21.1"""
    global _B
    if _B is None:
        with open(_PATH, encoding="utf-8") as f: _B = json.load(f)
    return _B


def problem(s):
    """None if the block id (e.g. ``"oak_stairs[facing=east,half=top]"``) is valid; otherwise the reason"""
    B = blocks()
    name, _, props = s.partition("[")
    if ":" not in name: name = "minecraft:" + name
    if name not in B: return "unknown block " + name
    if props:
        for kv in props.rstrip("]").split(","):
            k, _, v = kv.partition("=")
            if k not in B[name]: return "%s has no property %s" % (name, k)
            if v not in B[name][k]: return "%s: %s=%s is invalid (allowed: %s)" % (name, k, v, "/".join(B[name][k]))
    return None


def check_palette(palette):
    """[(block_id, reason)] for every invalid entry of a palette (e.g. ``Vox.pal``)"""
    return [(p, problem(p)) for p in palette if problem(p)]


def main(argv=None):
    """``python -m pelamodeleitor.blocks file.nbt|file.voxp`` or ``... blocks id [id ...]``"""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(main.__doc__); return 1
    pal = argv
    if len(argv) == 1 and os.path.isfile(argv[0]):
        from .vox import read_compact_palette
        pal = read_compact_palette(argv[0])[3]
    bad = check_palette(pal)
    print(len(pal), "blocks checked;", len(bad), "invalid")
    for p, m in bad: print("  ", p, "->", m)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
