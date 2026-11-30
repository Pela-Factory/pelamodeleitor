import json
import os

import numpy as np
from PIL import Image

import pelamodeleitor as pm
from pelamodeleitor import check, ik


def handmade(tmp_path):
    """a small file shaped like a hand-made Blockbench 5 model"""
    Image.new("RGBA", (32, 32), (200, 60, 60, 255)).save(tmp_path / "skin.png")
    groups = [{"uuid": "g-body", "name": "body", "origin": [0, 0, 0], "rotation": [0, 0, 0]},
              {"uuid": "g-arm", "name": "arm", "origin": [4, 10, 0], "rotation": [0, 0, 0]}]
    elements = [
        {"uuid": "c-body", "name": "body", "type": "cube", "from": [-4, 0, -2], "to": [4, 12, 2], "box_uv": True,
         "uv_offset": [0, 0], "faces": {f: {"texture": 0} for f in pm.FACES}},
        {"uuid": "c-slab", "name": "slab", "type": "cube", "from": [-2, 0, -2], "to": [2, 12, 1],  # same front plane
         "faces": {f: {"uv": [0, 0, 4, 4], "texture": 0} for f in pm.FACES}},
        {"uuid": "c-arm", "name": "arm", "type": "cube", "from": [4, 2, -1], "to": [6, 10, 1], "inflate": 0.25,
         "rotation": [10, 0, 20], "origin": [5, 10, 0], "faces": {f: {"uv": [8, 8, 10, 16], "texture": 0} for f in pm.FACES}},
        {"uuid": "m-1", "name": "blob", "type": "mesh", "vertices": {}, "faces": {}},
    ]
    outliner = [{"uuid": "g-body", "children": ["c-body", "c-slab", {"uuid": "g-arm", "children": ["c-arm"]}]}, "m-1"]
    anim = {"uuid": "a1", "name": "wave", "loop": "loop", "length": 1.0, "animators": {
        "g-arm": {"name": "arm", "type": "bone", "keyframes": [
            {"channel": "rotation", "time": 0, "data_points": [{"x": "0", "y": "0", "z": "0"}]},
            {"channel": "rotation", "time": 1, "data_points": [{"x": "0", "y": "0", "z": "-90"}]},
            {"channel": "position", "time": 0, "data_points": [{"x": "math.sin(q.anim_time)", "y": "0", "z": "0"}]}]},
        "effects": {"name": "Effects", "type": "effect", "keyframes": []}}}
    d = {"meta": {"format_version": "5.0", "model_format": "free", "box_uv": False}, "name": "handmade",
         "resolution": {"width": 32, "height": 32}, "elements": elements, "groups": groups, "outliner": outliner,
         "textures": [{"name": "skin.png", "path": "", "relative_path": "skin.png", "width": 32, "height": 32,
                       "uv_width": 32, "uv_height": 32, "source": ""}],
         "animations": [anim], "custom_field": {"keep": "me"}}
    p = tmp_path / "handmade.bbmodel"
    p.write_text(json.dumps(d))
    return str(p)


def test_load_handmade(tmp_path):
    m = pm.load_bbmodel(handmade(tmp_path))
    names = sorted(c.name for c in m.cubes)
    assert names == ["arm", "body", "slab"]
    assert m.skipped == [("blob", "mesh")]
    arm = [c for c in m.cubes if c.name == "arm"][0]
    assert arm.frm == [3.75, 1.75, -1.25] and arm.pivot == [5, 10, 0]
    assert arm.bone.name == "arm" and arm.bone.parent.name == "body"
    body = [c for c in m.cubes if c.name == "body"][0]
    assert body.uv["north"][:4] == (4, 4, 8, 12)                      # box UV: north starts at (depth, depth)
    dup, bad = pm.check_model(m)
    assert not dup and bad == [("arm", (("x", 10.0), ("z", 20.0)))]   # two axes: MEG4 rejects it
    assert any("Molang" in n for n in m.notes)
    pose = m.sample("wave", 0.5)
    assert abs(pose["g-arm"]["rotation"][2] + 45) < 1e-9


def test_render_imported_uses_texture(tmp_path):
    m = pm.load_bbmodel(handmade(tmp_path))
    img = np.array(m.render(size=(120, 120), center=(0, 6, 0), scale=6))
    red = (img[:, :, 0] > 120) & (img[:, :, 1] < 80)
    assert red.sum() > 200


def test_fix_and_save_roundtrip(tmp_path):
    src = handmade(tmp_path)
    m = pm.load_bbmodel(src)
    hits = pm.zfight(m)
    assert any({h[0].name, h[2].name} == {"body", "slab"} for h in hits)
    moved, left = pm.fix_zfight(m)
    assert moved and not left
    out = str(tmp_path / "fixed.bbmodel")
    m.export(out)                                                     # export = save back for imported models
    a, b = json.load(open(src)), json.load(open(out))
    assert b["custom_field"] == {"keep": "me"} and b["groups"] == a["groups"]
    arm_a = [e for e in a["elements"] if e["uuid"] == "c-arm"][0]
    arm_b = [e for e in b["elements"] if e["uuid"] == "c-arm"][0]
    assert arm_a == arm_b                                             # inflate kept out of from/to
    assert not pm.zfight(pm.load_bbmodel(out))


def test_overlaps_and_cli(tmp_path, capsys):
    p = handmade(tmp_path)
    m = pm.load_bbmodel(p)
    assert ik.check_anim_overlaps(m) == []                            # arm is a child of body: a joint
    code = check.main([p, "--overlaps", "--preview", str(tmp_path / "prev"), "--fix", str(tmp_path / "f.bbmodel")])
    out = capsys.readouterr().out
    assert code == 1 and "Z-fighting" in out and "MEG4" in out
    assert os.path.isfile(tmp_path / "prev" / "handmade_views.png")
    assert check.main([str(tmp_path / "f.bbmodel")]) == 1             # the 2-axis rotation is still reported
