"""Tiny voxel toolkit for building Minecraft structures by code.

A :class:`Vox` is a block grid with a palette (block ids with properties, e.g. ``"minecraft:oak_stairs[facing=east]"``).
Fill it with boxes, masks, cylinders, cones, pyramids and gothic arches; mix blocks per voxel with :class:`Mix`;
preview it as an isometric PNG with :func:`iso`; export it as a vanilla structure (``.nbt``, loadable with a
structure block or ``/place template``) with :func:`export_structure`, or as a compact binary with :func:`export_compact`.
"""
import gzip
import json
import math
import struct

import numpy as np
from PIL import Image, ImageDraw
from PIL import Image, ImageDraw

AIR = "minecraft:air"


def hash3(x, y, z, seed=0):
    """deterministic per-voxel random in [0,1)"""
    h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0x1000000)


_W = {}
def noise3(x, y, z, seed=0, freq=0.15, octaves=3):
    """smooth-ish noise in about [-1,1] from random plane waves (works on numpy arrays)"""
    key = (seed, octaves)
    if key not in _W:
        g = np.random.default_rng(seed); ws = []
        for o in range(octaves):
            for _ in range(6):
                d = g.normal(size=3); d /= np.linalg.norm(d)
                ws.append((d * (2 ** o), g.uniform(0, 2 * np.pi), 0.55 ** o))
        _W[key] = ws
    out = 0.0; tot = 0.0
    for d, ph, a in _W[key]:
        out = out + a * np.sin((x * d[0] + y * d[1] + z * d[2]) * freq + ph); tot += a
    return out / (tot * 0.45)


class Mix:
    """weighted random block mix (per voxel, deterministic)"""
    def __init__(self, *pairs, seed=1, noise=0.0):
        self.blocks = [b for b, _ in pairs]; w = np.array([w for _, w in pairs], float)
        self.cum = np.cumsum(w / w.sum()); self.seed = seed; self.noise = noise


class Vox:
    def __init__(self, W, H, D):
        self.W, self.H, self.D = W, H, D
        self.a = np.zeros((W, H, D), np.int32)
        self.pal = [AIR]; self.idx = {AIR: 0}
        self.markers = []
        self.lock = np.zeros((W, H, D), bool)     # voxels protected from later passes (e.g. your own erosion)

    def id(self, b):
        if b not in self.idx:
            self.idx[b] = len(self.pal); self.pal.append(b)
        return self.idx[b]

    def _resolve(self, b, X, Y, Z):
        if isinstance(b, str):
            return np.full(X.shape, self.id(b), np.int32)
        if isinstance(b, Mix):
            r = hash3(X.astype(np.int64), Y.astype(np.int64), Z.astype(np.int64), b.seed)
            if b.noise:
                r = np.clip(r * (1 - b.noise) + (noise3(X, Y, Z, b.seed, 0.22) * 0.5 + 0.5) * b.noise, 0, 0.9999)
            k = np.searchsorted(b.cum, r, side="right")
            ids = np.array([self.id(bb) for bb in b.blocks], np.int32)
            return ids[np.clip(k, 0, len(ids) - 1)]
        if callable(b):
            return b(self, X, Y, Z)
        raise TypeError(b)

    def region(self, x0, y0, z0, x1, y1, z1):
        x0, x1 = max(0, min(x0, x1)), min(self.W - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(self.H - 1, max(y0, y1))
        z0, z1 = max(0, min(z0, z1)), min(self.D - 1, max(z0, z1))
        if x1 < x0 or y1 < y0 or z1 < z0: return None
        X, Y, Z = np.mgrid[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
        return (slice(x0, x1 + 1), slice(y0, y1 + 1), slice(z0, z1 + 1)), X, Y, Z

    def fill(self, x0, y0, z0, x1, y1, z1, b, mask=None, only_air=False, lock=False):
        r = self.region(x0, y0, z0, x1, y1, z1)
        if r is None: return
        sl, X, Y, Z = r
        m = np.ones(X.shape, bool) if mask is None else mask(X, Y, Z)
        if only_air: m &= self.a[sl] == 0
        if not m.any(): return
        ids = self._resolve(b, X, Y, Z)
        sub = self.a[sl]; sub[m] = ids[m]
        if lock: self.lock[sl][m] = True

    def carve(self, x0, y0, z0, x1, y1, z1, mask=None, lock=False):
        r = self.region(x0, y0, z0, x1, y1, z1)
        if r is None: return
        sl, X, Y, Z = r
        m = np.ones(X.shape, bool) if mask is None else mask(X, Y, Z)
        sub = self.a[sl]; sub[m] = 0
        if lock: self.lock[sl][m] = True

    def set(self, x, y, z, b, lock=False):
        if 0 <= x < self.W and 0 <= y < self.H and 0 <= z < self.D:
            self.a[x, y, z] = self.id(b) if isinstance(b, str) else self._resolve(b, np.array([x]), np.array([y]), np.array([z]))[0]
            if lock: self.lock[x, y, z] = True

    def get(self, x, y, z):
        if 0 <= x < self.W and 0 <= y < self.H and 0 <= z < self.D: return self.pal[self.a[x, y, z]]
        return AIR

    def mark(self, kind, x, y, z, **kw):
        self.markers.append(dict(kind=kind, x=int(x), y=int(y), z=int(z), **kw))

    # ------------------------------------------------------------------ shapes
    def cyl(self, cx, cz, r, y0, y1, b, hollow=None, **kw):
        def m(X, Y, Z):
            d = np.hypot(X - cx, Z - cz)
            k = d <= r + 0.35
            if hollow: k &= d > r - hollow + 0.35
            return k
        self.fill(int(cx - r - 1), y0, int(cz - r - 1), int(cx + r + 1), y1, int(cz + r + 1), b, m, **kw)

    def cone(self, cx, cz, r, y0, h, b, **kw):
        """solid cone/spire: radius r at y0 shrinking to 0 at y0+h"""
        def m(X, Y, Z):
            rr = r * (1 - (Y - y0) / h)
            return np.hypot(X - cx, Z - cz) <= rr + 0.3
        self.fill(int(cx - r - 1), y0, int(cz - r - 1), int(cx + r + 1), y0 + h, int(cz + r + 1), b, m, **kw)

    def pyramid(self, x0, z0, x1, z1, y0, h, b, **kw):
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; hx, hz = (x1 - x0) / 2, (z1 - z0) / 2
        def m(X, Y, Z):
            f = 1 - (Y - y0) / h
            return (np.abs(X - cx) <= hx * f + 0.3) & (np.abs(Z - cz) <= hz * f + 0.3)
        self.fill(x0, y0, z0, x1, y0 + h, z1, b, m, **kw)


def arch_mask(cu, w, y0, hs, axis):
    """gothic (equilateral) pointed arch opening: centre cu along `axis` ('x' or 'z'), width w,
    vertical sides up to y0+hs, then two arcs of radius w meeting at the point."""
    def m(X, Y, Z):
        u = (X if axis == "x" else Z) - cu
        v = Y - (y0 + hs)
        half = w / 2.0
        straight = (np.abs(u) <= half) & (Y >= y0) & (v <= 0)
        pointed = (v > 0) & ((u + half) ** 2 + v ** 2 <= w ** 2) & ((u - half) ** 2 + v ** 2 <= w ** 2) & (np.abs(u) <= half)
        return straight | pointed
    return m


def arch_top(w, hs):
    """height of the arch point above y0"""
    half = w / 2.0
    return hs + math.sqrt(max(0.0, w * w - half * half))


# ====================================================================== preview
COLORS = {}       # your own overrides: {"stone": (r, g, b)}; unknown blocks are drawn magenta


def col_of(b):
    base = b.split("[")[0].replace("minecraft:", "")
    if base in COLORS: return COLORS[base]
    C = {
        "calcite": (224, 226, 222), "polished_diorite": (196, 197, 200), "diorite": (186, 186, 190),
        "quartz_bricks": (236, 232, 224), "smooth_quartz": (238, 233, 226), "chiseled_quartz_block": (230, 225, 215),
        "quartz_pillar": (233, 229, 221), "quartz_block": (236, 230, 223), "snow_block": (250, 254, 255), "snow": (248, 253, 255),
        "packed_ice": (140, 180, 250), "blue_ice": (110, 160, 252), "ice": (160, 190, 250),
        "light_blue_stained_glass": (120, 170, 230), "blue_stained_glass": (60, 90, 200),
        "light_blue_stained_glass_pane": (120, 170, 230), "blue_stained_glass_pane": (60, 90, 200),
        "iron_bars": (120, 124, 130), "soul_lantern": (90, 210, 230), "chain": (60, 64, 72), "soul_campfire": (80, 200, 230),
        "light_blue_carpet": (90, 180, 220), "blue_carpet": (60, 70, 170), "white_carpet": (235, 237, 237), "bone_block": (228, 224, 200),
        "sea_lantern": (190, 225, 222), "lapis_block": (35, 70, 150), "white_wool": (235, 237, 237), "light_blue_wool": (70, 180, 220),
        "prismarine_bricks": (100, 170, 160), "dark_prismarine": (50, 90, 80), "powder_snow": (245, 250, 252), "cobweb": (220, 220, 225),
        "smooth_quartz_stairs": (238, 233, 226), "quartz_stairs": (236, 230, 223), "polished_diorite_stairs": (196, 197, 200),
        "smooth_quartz_slab": (238, 233, 226), "polished_diorite_slab": (196, 197, 200), "diorite_wall": (186, 186, 190),
        "white_stained_glass": (240, 245, 250), "white_stained_glass_pane": (240, 245, 250), "barrier": (255, 0, 0),
        "polished_deepslate": (70, 72, 78), "chiseled_polished_blackstone": (40, 38, 48), "lodestone": (150, 150, 155),
        "end_rod": (240, 230, 220), "skeleton_skull": (220, 220, 200), "chest": (160, 110, 50), "lectern": (160, 120, 70),
        "bookshelf": (120, 90, 60), "chiseled_bookshelf": (120, 90, 60), "cyan_stained_glass_pane": (40, 140, 160),
        "netherrack": (110, 50, 50), "light_blue_glazed_terracotta": (95, 165, 210), "white_glazed_terracotta": (220, 230, 225),
        "lava": (230, 110, 20), "bedrock": (50, 50, 52), "basalt": (80, 80, 86), "blackstone": (40, 36, 44), "magma_block": (150, 60, 20),
        "warped_wart_block": (20, 120, 120), "warped_nylium": (40, 110, 100), "crimson_nylium": (130, 30, 30), "nether_wart_block": (120, 10, 10),
        "warped_stem": (60, 90, 90), "crimson_stem": (100, 40, 50), "shroomlight": (240, 150, 70), "glowstone": (220, 190, 110),
        "soul_sand": (80, 62, 50), "soul_soil": (75, 58, 46), "gravel": (130, 125, 125), "nether_quartz_ore": (150, 100, 95),
        "nether_gold_ore": (150, 100, 50), "ancient_debris": (100, 70, 60), "fire": (240, 140, 30), "soul_fire": (60, 200, 220),
        "polished_blackstone_bricks": (48, 42, 54), "nether_bricks": (60, 30, 36), "bone_block": (228, 224, 200),
        "weeping_vines": (140, 20, 20), "twisting_vines": (20, 140, 130), "weeping_vines_plant": (140, 20, 20), "twisting_vines_plant": (20, 140, 130), "crimson_roots": (130, 20, 30), "warped_roots": (20, 130, 120),
        "crimson_fungus": (150, 30, 30), "warped_fungus": (30, 140, 120), "nether_sprouts": (20, 140, 120), "red_mushroom": (200, 30, 30),
        "brown_mushroom": (150, 110, 80), "obsidian": (20, 15, 30), "crying_obsidian": (40, 20, 80), "spawner": (30, 40, 50),
        "smooth_basalt": (70, 70, 78), "tuff": (100, 100, 92), "deepslate_tiles": (55, 55, 60), "cracked_deepslate_tiles": (60, 60, 64),
        "polished_tuff": (110, 112, 104), "chiseled_tuff": (105, 106, 98), "tuff_bricks": (98, 100, 94), "iron_chain": (60, 64, 72),
        "polished_diorite_wall": (196, 197, 200), "polished_diorite_slab": (196, 197, 200), "blue_wall_banner": (40, 60, 170),
        "anvil": (70, 70, 74), "chipped_anvil": (70, 70, 74), "damaged_anvil": (70, 70, 74), "grindstone": (130, 130, 130),
        "blast_furnace": (90, 90, 96), "smithing_table": (60, 50, 60), "powder_snow_cauldron": (230, 240, 250), "structure_void": (40, 30, 30),
        "cracked_stone_bricks": (115, 115, 115), "stone_bricks": (122, 122, 122), "mossy_stone_bricks": (110, 120, 100),
    }
    return C.get(base, (255, 0, 255))


def iso(v, path, scale=4, cut=None, yaw=0, title=None):
    """isometric preview PNG; yaw 0 = looking from +x+z (south-east); ``cut`` = index expression to hide
    (e.g. ``np.s_[:, 40:, :]`` for a cutaway)"""
    a = v.a
    a = a.copy()
    if "minecraft:structure_void" in v.idx: a[a == v.idx["minecraft:structure_void"]] = 0
    if cut is not None: a[cut] = 0
    W, H, D = a.shape
    if yaw == 1: a = a[::-1, :, :]      # from south-west
    if yaw == 2: a = a[::-1, :, ::-1]   # from north-west
    if yaw == 3: a = a[:, :, ::-1]      # from north-east
    W, H, D = a.shape
    solid = a != 0
    s = scale
    IW = int((W + D) * s * 1.0) + 40; IH = int((W + D) * s * 0.5 + H * s * 1.15) + 40
    img = Image.new("RGB", (IW, IH), (24, 26, 34)); dr = ImageDraw.Draw(img)
    ox = D * s + 20; oy = H * s * 1.15 + 20
    pal_col = [col_of(b) for b in v.pal]
    def P(x, y, z):  # world -> screen (x toward right-down, z toward left-down)
        return (ox + (x - z) * s, oy + (x + z) * s * 0.5 - y * s * 1.15)
    # visible voxels: any face toward +x, +y, +z exposed
    pad = np.pad(solid, 1)
    ex = ~pad[2:, 1:-1, 1:-1]; ey = ~pad[1:-1, 2:, 1:-1]; ez = ~pad[1:-1, 1:-1, 2:]
    vis = solid & (ex | ey | ez)
    xs, ys, zs = np.nonzero(vis)
    order = np.lexsort((ys, xs + zs))
    for i in order:
        x, y, z = int(xs[i]), int(ys[i]), int(zs[i])
        c = pal_col[a[x, y, z]]
        n = 0.92 + 0.08 * hash3(x, y, z, 7)
        if ey[x, y, z]:
            pts = [P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
            dr.polygon(pts, fill=tuple(int(min(255, k * 1.0 * n)) for k in c))
        if ex[x, y, z]:
            pts = [P(x + 1, y, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x + 1, y, z + 1)]
            dr.polygon(pts, fill=tuple(int(k * 0.78 * n) for k in c))
        if ez[x, y, z]:
            pts = [P(x, y, z + 1), P(x + 1, y, z + 1), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
            dr.polygon(pts, fill=tuple(int(k * 0.62 * n) for k in c))
    if title: dr.text((10, 10), title, fill=(230, 230, 240))
    img.save(path)
    return img


# ====================================================================== export
def _nbt_str(s):
    b = s.encode("utf-8"); return struct.pack(">H", len(b)) + b


def _nbt(tag, value):
    """payload of an NBT tag. tag: 'int', 'str', ('list', inner_tag), 'compound' (dict of (tag, value))"""
    if tag == "int": return struct.pack(">i", value)
    if tag == "str": return _nbt_str(value)
    if tag == "compound":
        out = b""
        for k, (t, v) in value.items():
            out += bytes([_ID[t if isinstance(t, str) else t[0]]]) + _nbt_str(k) + _nbt(t, v)
        return out + b"\x00"
    if isinstance(tag, tuple) and tag[0] == "list":
        inner = tag[1]
        out = bytes([_ID[inner if isinstance(inner, str) else inner[0]] if value else 0]) + struct.pack(">i", len(value))
        return out + b"".join(_nbt(inner, v) for v in value)
    raise TypeError(tag)


_ID = {"int": 3, "str": 8, "list": 9, "compound": 10}


def export_structure(v, path, data_version=3955, include_air=False):
    """Vanilla structure template (gzip NBT), the format structure blocks and ``/place template`` read.
    ``data_version`` 3955 = Minecraft 1.21.1. Air is left out by default (those voxels keep whatever the world
    has); pass include_air=True to clear them. ``minecraft:structure_void`` is always left out."""
    pal, remap = [], {}
    for i, b in enumerate(v.pal):
        if b == "minecraft:structure_void" or (b == AIR and not include_air): continue
        name, _, props = b.partition("[")
        if ":" not in name: name = "minecraft:" + name
        entry = {"Name": ("str", name)}
        if props:
            entry["Properties"] = ("compound", {k: ("str", val) for k, _, val in
                                                (kv.partition("=") for kv in props.rstrip("]").split(","))})
        remap[i] = len(pal); pal.append(entry)
    blocks = []
    xs, ys, zs = np.nonzero(np.isin(v.a, list(remap)))
    for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        blocks.append({"pos": (("list", "int"), [x, y, z]), "state": ("int", remap[int(v.a[x, y, z])])})
    root = {"DataVersion": ("int", data_version),
            "size": (("list", "int"), [v.W, v.H, v.D]),
            "palette": (("list", "compound"), pal),
            "blocks": (("list", "compound"), blocks),
            "entities": (("list", "compound"), [])}
    with gzip.open(path, "wb") as f:
        f.write(b"\x0a" + _nbt_str("") + _nbt("compound", root))
    return path


MAGIC = b"VOXP"


def export_compact(v, path, meta=None):
    """Compact binary for very large builds (no size limit, small files), to read with your own loader:
    gzip of: magic 'VOXP', W, H, D (big-endian int32), palette (len-prefixed UTF-8 JSON list), meta (len-prefixed
    JSON, e.g. v.markers), then one varint palette id per voxel, index = (y*D + z)*W + x (y slowest)."""
    pal = json.dumps(v.pal).encode("utf-8")
    mj = json.dumps(meta if meta is not None else {"markers": v.markers}, ensure_ascii=False).encode("utf-8")
    body = bytearray()
    body += MAGIC + struct.pack(">iii", v.W, v.H, v.D)
    body += struct.pack(">i", len(pal)) + pal + struct.pack(">i", len(mj)) + mj
    flat = np.transpose(v.a, (1, 2, 0)).reshape(-1)
    for val in flat.tolist():
        while val >= 0x80:
            body.append((val & 0x7F) | 0x80); val >>= 7
        body.append(val)
    with gzip.open(path, "wb") as f: f.write(bytes(body))
    return path


def read_compact_palette(path):
    """(W, H, D, palette, meta) of a file written by :func:`export_compact`"""
    raw = gzip.open(path).read()
    assert raw[:4] == MAGIC, "not a compact voxel file"
    W, H, D = struct.unpack(">iii", raw[4:16])
    n = struct.unpack(">i", raw[16:20])[0]; pal = json.loads(raw[20:20 + n])
    k = 20 + n; mn = struct.unpack(">i", raw[k:k + 4])[0]
    return W, H, D, pal, json.loads(raw[k + 4:k + 4 + mn])
