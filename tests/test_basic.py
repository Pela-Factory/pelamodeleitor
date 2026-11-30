import gzip
import json
import math
import os
import runpy
import struct
import sys

import numpy as np
import pytest

import pelamodeleitor as pm
from pelamodeleitor import blocks, ik, vox

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "examples")


def small_model():
    m = pm.Model("t", ppu=4)
    b = m.bone("body", (0, 4, 0))
    m.box(b, (0, 4, 0), (4, 4, 4), pm.stone())
    m.anim("idle", 1.0, {b: {"rotation": [(0, (0, 0, 0)), (1, (0, 90, 0))]}})
    return m, b


def test_export_is_valid_bbmodel(tmp_path):
    m, b = small_model()
    path = m.export(str(tmp_path / "t.bbmodel"))
    d = json.load(open(path))
    assert d["meta"]["model_format"] == "free"
    assert len(d["elements"]) == 1 and d["elements"][0]["type"] == "cube"
    assert d["textures"][0]["source"].startswith("data:image/png;base64,")
    assert d["animations"][0]["name"] == "idle"
    assert d["outliner"][0]["children"][0]["name"] == "body"
    # every face points inside the atlas
    W = d["resolution"]["width"]
    for f in d["elements"][0]["faces"].values():
        x0, y0, x1, y1 = f["uv"]
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= W


def test_check_model_finds_problems():
    m = pm.Model("t")
    a = m.bone("arm", (0, 0, 0)); m.bone("arm", (1, 0, 0))
    m.box(a, (0, 0, 0), (1, 1, 1), pm.stone(), rot=("y", 30))
    dup, bad = pm.check_model(m)
    assert dup == ["arm"] and len(bad) == 1


def test_zfight_detect_and_fix():
    m = pm.Model("t")
    b = m.bone("b", (0, 0, 0))
    m.box(b, (0, 0, 0), (4, 4, 4), pm.stone())
    m.box(b, (0, 0, 0), (2, 4, 2), pm.stone())          # same top and bottom planes
    assert pm.zfight(m)
    moved, left = pm.fix_zfight(m)
    assert moved > 0 and not left


def test_prism_has_no_zfight():
    m = pm.Model("t")
    b = m.bone("b", (0, 0, 0))
    m.prism(b, (0, 4, 0), 6, 8, pm.stone(), sides=16)
    assert not pm.zfight(m)
    assert not any(pm.check_model(m))


def test_render_and_sample():
    m, b = small_model()
    m._pack()
    pose = m.sample("idle", 0.5)
    assert abs(pose[b.uuid]["rotation"][1] - 45) < 1e-9
    img = m.render(size=(80, 80), center=(0, 4, 0), pose=pose)
    a = np.array(img)
    assert a.shape == (80, 80, 3) and a.std() > 5                  # something was drawn


def test_two_bone_ik_reaches_target():
    m = pm.Model("leg")
    hip = m.bone("hip", (0, 13, 0))
    th = m.bone("thigh", (0, 13, 0), hip)
    sh = m.bone("shin", (0, 7, 0), th)
    ft = m.bone("foot", (0, 1, 0), sh)
    target = (0.0, 1.0, -2.0)
    pose = {hip: {"position": (0, -1.5, 0)}}
    sol, err = ik.two_bone_ik(th, sh, ft, target, ik.FK(pose).M(hip), pitch=0.0)
    assert err < 0.05
    pose.update({th: (sol[0], 0, sol[1]), sh: (sol[2], 0, 0), ft: tuple(sol[3:])})
    fk = ik.FK(pose)
    assert np.allclose(fk.p(ft, ft.origin), target, atol=0.05)
    # foot stays flat: its local up axis is still world up
    assert np.allclose(fk.d(ft, (0, 1, 0)), (0, 1, 0), atol=0.02)


def test_foot_steps_and_simplify():
    f = ik.Foot(0, 0, ankle_y=1).step(0.0, 1.0, (0, -4), height=2)
    assert f.at(0.0)[:3] == (0, 1, 0) and f.at(2.0)[:3] == (0, 1, -4)
    assert f.at(0.5)[1] > 2.5
    keys = [(i / 10, (i, 0, 0)) for i in range(11)]
    assert len(ik.simplify_keys(keys, 0.01)) == 2


def test_obb_depth():
    A = (np.zeros(3), np.eye(3))
    assert ik.obb_depth(A, (np.array([1.5, 0, 0]), np.eye(3))) == pytest.approx(0.5)
    assert ik.obb_depth(A, (np.array([3.0, 0, 0]), np.eye(3))) == 0.0
    d = ik.obb_depths(np.zeros((1, 3)), np.eye(3)[None], np.array([[1.5, 0, 0]]), np.eye(3)[None])
    assert d[0] == pytest.approx(0.5)


def test_vox_structure_and_blocks(tmp_path):
    v = vox.Vox(8, 6, 8)
    v.fill(0, 0, 0, 7, 0, 7, "minecraft:stone_bricks")
    v.cyl(4, 4, 2, 1, 4, vox.Mix(("minecraft:stone", 3), ("minecraft:cobblestone", 1)))
    v.set(4, 5, 4, "minecraft:oak_stairs[facing=east]")
    assert not blocks.check_palette(v.pal)
    assert blocks.problem("minecraft:oak_stairs[facing=up]")
    assert blocks.problem("minecraft:not_a_block")
    p = vox.export_structure(v, str(tmp_path / "s.nbt"))
    raw = gzip.open(p).read()
    assert raw[0] == 10 and b"DataVersion" in raw and b"minecraft:stone_bricks" in raw
    p2 = vox.export_compact(v, str(tmp_path / "s.voxp"))
    W, H, D, pal, meta = vox.read_compact_palette(p2)
    assert (W, H, D) == (8, 6, 8) and pal == v.pal
    vox.iso(v, str(tmp_path / "iso.png"), scale=3)
    assert os.path.getsize(str(tmp_path / "iso.png")) > 0


def test_minimal_example_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["minimal.py", str(tmp_path)])
    runpy.run_path(os.path.join(EXAMPLES, "minimal.py"), run_name="__main__")
    d = json.load(open(tmp_path / "spinning_block.bbmodel"))
    assert d["animations"][0]["length"] == 2.0
