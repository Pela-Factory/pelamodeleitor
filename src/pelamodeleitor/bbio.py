"""Open any Blockbench ``.bbmodel`` (hand-made or not) as a :class:`~pelamodeleitor.core.Model`.

The imported model works with every tool of the library: ``zfight`` / ``fix_zfight``, ``check_model``,
``render`` / previews with the model's own textures, ``sample`` of its animations and the overlap checks of
:mod:`pelamodeleitor.ik`. Saving it back (:func:`save_bbmodel` or ``Model.export``) rewrites only what the tools
changed (cube ``from`` / ``to``); everything else in the file is kept as it was.

Supported: cubes (with per-face UV or box UV, inflate, any rotation and pivot), groups (Blockbench 4 and 5
layouts), embedded or external textures, bone animations. Meshes, locators and other non-cube elements are
listed in ``model.skipped`` and ignored.
"""
import base64
import copy
import io
import json
import math
import os

from PIL import Image

from .core import FACES, Bone, Cube, Model

__all__ = ["load_bbmodel", "save_bbmodel"]


def _num(v):
    """keyframe value -> float (Molang expressions that are not plain numbers become 0)"""
    try:
        return float(v)
    except (TypeError, ValueError):
        try:
            return float(str(v).strip().replace(",", "."))
        except ValueError:
            return None


def _load_texture(t, base_dir):
    src = t.get("source") or ""
    if src.startswith("data:image"):
        return Image.open(io.BytesIO(base64.b64decode(src.split(",", 1)[1]))).convert("RGBA")
    for p in (t.get("path"), os.path.join(base_dir, t.get("relative_path") or ""), os.path.join(base_dir, t.get("name") or "")):
        if p and os.path.isfile(p):
            return Image.open(p).convert("RGBA")
    return None


def _box_uv(e):
    """per-face UV rectangles of a box-UV cube (Blockbench layout)"""
    u, v = e.get("uv_offset", [0, 0])
    dx, dy, dz = (math.floor(e["to"][i] - e["from"][i] + 1e-6) for i in range(3))
    return {"up": [u + dz, v, u + dz + dx, v + dz], "down": [u + dz + dx, v + dz, u + dz + 2 * dx, v],
            "east": [u, v + dz, u + dz, v + dz + dy], "north": [u + dz, v + dz, u + dz + dx, v + dz + dy],
            "west": [u + dz + dx, v + dz, u + 2 * dz + dx, v + dz + dy],
            "south": [u + 2 * dz + dx, v + dz, u + 2 * dz + 2 * dx, v + dz + dy]}


def load_bbmodel(path):
    """read a .bbmodel into a Model (``model.source`` keeps the original JSON for saving)"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(path))
    m = Model(d.get("name") or os.path.splitext(os.path.basename(path))[0])
    m.source, m.source_path, m.skipped, m.notes = d, path, [], []
    m.root.name = ""                                      # synthetic root: not a bone of the file
    m.root.uuid = "__root__"

    # ---------------------------------------------------------------- textures -> one atlas (stacked)
    res = d.get("resolution", {})
    imgs, offs, scale = [], [], []
    y = 0
    for t in d.get("textures", []):
        im = _load_texture(t, base_dir)
        if im is None:
            m.notes.append("texture %r not found: its faces render grey" % t.get("name"))
            im = Image.new("RGBA", (16, 16), (150, 150, 150, 255))
        uw = t.get("uv_width") or res.get("width") or im.width
        uh = t.get("uv_height") or res.get("height") or im.height
        imgs.append(im); offs.append(y); scale.append((im.width / uw, im.height / uh)); y += im.height
    W = max([im.width for im in imgs] + [16])
    m.img = Image.new("RGBA", (W, max(y, 16)), (0, 0, 0, 0))
    for im, oy in zip(imgs, offs):
        m.img.paste(im, (0, oy))
    m.tex = W
    tex_index = {}
    for i, t in enumerate(d.get("textures", [])):
        tex_index[i] = i
        for k in ("uuid", "id"):
            if t.get(k) is not None: tex_index[t[k]] = i

    # ---------------------------------------------------------------- groups and cubes
    groups = {g["uuid"]: g for g in d.get("groups", []) if isinstance(g, dict) and "uuid" in g}   # Blockbench 5
    elements = {e["uuid"]: e for e in d.get("elements", [])}
    m.by_uuid = {}
    placed = set()

    def add_cube(e, bone):
        if e.get("type", "cube") != "cube":
            m.skipped.append((e.get("name"), e.get("type"))); return
        inf = float(e.get("inflate", 0) or 0)
        frm = [float(v) - inf for v in e["from"]]; to = [float(v) + inf for v in e["to"]]
        c = Cube(e.get("name", "cube"), frm, to, bone, None)
        c.uuid = e["uuid"]; c.inflate = inf
        rot = e.get("rotation")
        if rot and any(abs(float(a)) > 1e-9 for a in rot):
            c.rot3 = [float(a) for a in rot]
            c.pivot = [float(v) for v in e.get("origin", [(frm[i] + to[i]) / 2 for i in range(3)])]
        faces = e.get("faces", {})
        box = _box_uv(e) if (e.get("box_uv") and any("uv" not in faces.get(f, {}) for f in FACES)) else {}
        for f in FACES:
            fd = faces.get(f)
            if fd is None or fd.get("texture") is None: c.uv[f] = None; continue
            ti = tex_index.get(fd["texture"])
            uv = fd.get("uv") or box.get(f)
            if ti is None or uv is None: c.uv[f] = None; continue
            sx, sy = scale[ti]
            x0, y0, x1, y1 = uv
            c.uv[f] = (x0 * sx, y0 * sy + offs[ti], (x1 - x0) * sx, (y1 - y0) * sy, int(fd.get("rotation", 0) or 0) % 360)
        m.cubes.append(c); m.by_uuid[c.uuid] = c; placed.add(c.uuid)

    def add_group(g, parent):
        if isinstance(g, str):
            if g in elements: add_cube(elements[g], parent)
            return
        info = dict(groups.get(g.get("uuid"), {})); info.update({k: v for k, v in g.items() if k != "children"})
        b = Bone(info.get("name", "group"), [float(v) for v in info.get("origin", [0, 0, 0])],
                 [float(v) for v in info.get("rotation", [0, 0, 0])], parent)
        b.uuid = info.get("uuid", b.uuid)
        m.by_uuid[b.uuid] = b
        for ch in g.get("children", []):
            add_group(ch, b)
    for g in d.get("outliner", []):
        add_group(g, m.root)
    for u, e in elements.items():                         # elements outside the outliner
        if u not in placed and e.get("type", "cube") == "cube" and u not in m.by_uuid: add_cube(e, m.root)

    # ---------------------------------------------------------------- animations (bone channels, numeric)
    molang = 0
    for a in d.get("animations", []):
        a2 = {k: v for k, v in a.items() if k != "animators"}
        a2["length"] = float(a.get("length", 0) or 0)
        a2["animators"] = {}
        for uid, an in (a.get("animators") or {}).items():
            if an.get("type", "bone") != "bone" or uid not in m.by_uuid: continue
            kfs = []
            for kf in an.get("keyframes", []):
                if kf.get("channel") not in ("rotation", "position", "scale") or not kf.get("data_points"): continue
                dp = kf["data_points"][0]
                vals = [_num(dp.get(c, 0)) for c in "xyz"]
                if any(v is None for v in vals):
                    molang += 1
                    vals = [v if v is not None else (1.0 if kf["channel"] == "scale" else 0.0) for v in vals]
                kfs.append({"channel": kf["channel"], "time": float(kf.get("time", 0)),
                            "data_points": [{c: str(v) for c, v in zip("xyz", vals)}]})
            a2["animators"][uid] = {"name": an.get("name"), "type": "bone", "keyframes": kfs}
        m.anims.append(a2)
    if molang:
        m.notes.append("%d keyframes use Molang expressions: sampled as 0 (previews and overlap checks are approximate)" % molang)
    if m.skipped:
        m.notes.append("%d non-cube elements ignored (meshes, locators...)" % len(m.skipped))
    return m


def save_bbmodel(m, path):
    """write an imported model back: the original file with the current cube from/to (e.g. after fix_zfight)"""
    d = copy.deepcopy(m.source)
    changed = 0
    for e in d.get("elements", []):
        c = m.by_uuid.get(e.get("uuid"))
        if not isinstance(c, Cube): continue
        frm = [round(v + c.inflate, 6) for v in c.frm]; to = [round(v - c.inflate, 6) for v in c.to]
        if any(abs(a - float(b)) > 1e-9 for a, b in zip(frm + to, list(e["from"]) + list(e["to"]))):
            e["from"], e["to"] = frm, to; changed += 1
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    m.saved_changes = changed
    return path
