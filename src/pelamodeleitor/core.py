"""Core of pelamodeleitor: build Blockbench (.bbmodel, Generic/free format) models for ModelEngine 4 from code.

- bones, cubes and keyframe animations
- per-face texture atlas at `ppu` pixels per unit, painted by code with procedural materials
- helpers for octagonal/16-gon prisms (MEG4 cube rotations are limited to one axis, multiples of 22.5)
- numpy z-buffer preview renderer (no Blockbench needed)
- z-fighting detector/fixer and a MEG4 sanity check
"""
import json, math, uuid, base64, io, random
import numpy as np
from PIL import Image, ImageDraw

def U(): return str(uuid.uuid4())
def hexc(h, a=255):
    h = h.lstrip('#'); return (int(h[0:2],16), int(h[2:4],16), int(h[4:6],16), a)
def mul(c, f): return tuple(max(0,min(255,int(round(v*f)))) for v in c[:3]) + (c[3] if len(c)>3 else 255,)
def mix(a, b, t): return tuple(int(round(a[i]+(b[i]-a[i])*t)) for i in range(3)) + (255,)

FACES = ("north","east","south","west","up","down")
# bones that previews and the z-fighting check ignore: the MEG4 hitbox bone and hitbox-tagged bones (ob_ / b_)
SKIP_PREFIXES = ("ob_", "b_")

def _skip_bone(b):
    return b.name == "hitbox" or b.name.startswith(SKIP_PREFIXES)
ZG = 0.06          # min separation (model units) between near-coplanar faces -> no z-fighting in game

# ======================================================================= materials
# A material is fn(canvas) -> paints canvas.img (RGBA) ; canvas knows face, size in units, ppu, rnd.
class Canvas:
    def __init__(self, img, face, wu, hu, ppu, rnd):
        self.img, self.face, self.wu, self.hu, self.ppu, self.rnd = img, face, wu, hu, ppu, rnd
        self.W, self.H = img.size
        self.d = ImageDraw.Draw(img)
        self.nrng = np.random.default_rng(rnd.randrange(1 << 30))
    # drawing in units, origin = top-left of the face texture
    def rect(self, x0, y0, x1, y1, c):
        p = self.ppu
        X0, Y0 = int(round(x0*p)), int(round(y0*p)); X1, Y1 = int(round(x1*p))-1, int(round(y1*p))-1
        if X1 >= X0 and Y1 >= Y0: self.d.rectangle([X0, Y0, X1, Y1], fill=c)
    def px(self, x, y, c):
        if 0 <= x < self.W and 0 <= y < self.H: self.img.putpixel((int(x), int(y)), c)
    def get(self, x, y): return self.img.getpixel((x, y))
    def line_px(self, pts, c, w=1): self.d.line(pts, fill=c, width=w)
    # face-centered unit coords helpers: cx = horizontal center
    @property
    def cx(self): return self.wu/2

def _noise(cv, base, amp, speck=0.0, speck_amp=0.18):
    a = np.array(base[:3], float)
    H, W = cv.H, cv.W
    g = cv.nrng
    n = g.uniform(-amp, amp, (H, W))
    if speck:
        n = n + (g.random((H, W)) < speck) * g.choice((-speck_amp, speck_amp), (H, W))
    arr = np.clip(a[None,None,:]*(1+n[:,:,None]), 0, 255).astype(np.uint8)
    out = np.dstack([arr, np.full((H,W), 255, np.uint8)])
    cv.img.paste(Image.fromarray(out, "RGBA"), (0,0))

def _edges(cv, f=0.82, ao=0.0):
    """darken 1px border (defined edges) and optional bottom AO gradient on side faces"""
    if getattr(cv, "noedge", False): return
    a = np.array(cv.img).astype(float)
    H, W = a.shape[:2]
    if ao and cv.face not in ("up","down"):
        g = np.linspace(1.0, 1.0-ao, H)[:,None,None]; a[:,:,:3] *= g
    if W > 2 and H > 2 and f != 1:
        a[0,:,:3] *= f; a[-1,:,:3] *= f; a[:,0,:3] *= f; a[:,-1,:3] *= f
    cv.img.paste(Image.fromarray(np.clip(a,0,255).astype(np.uint8), "RGBA"), (0,0))

def concrete(col, edge=0.85, ao=0.10):
    def m(cv): _noise(cv, col, 0.025); _edges(cv, edge, ao)
    return m
def powder(col, edge=0.85, ao=0.10):
    def m(cv): _noise(cv, col, 0.05, speck=0.18, speck_amp=0.12); _edges(cv, edge, ao)
    return m
def wool(col, edge=0.86, ao=0.12):
    def m(cv):
        _noise(cv, col, 0.06, speck=0.25, speck_amp=0.10)
        # little diagonal fibers
        for _ in range(cv.W*cv.H//18):
            x, y = cv.rnd.randrange(cv.W), cv.rnd.randrange(cv.H)
            cv.px(x, y, mul(col, 0.88)); cv.px(x+1, y+1, mul(col, 0.92))
        _edges(cv, edge, ao)
    return m
def skin(col, edge=0.88, ao=0.14):
    def m(cv): _noise(cv, col, 0.035, speck=0.06, speck_amp=0.07); _edges(cv, edge, ao)
    return m
def metal(col, edge=0.75, rivets=True, ao=0.12):
    def m(cv):
        _noise(cv, col, 0.03)
        for y in range(cv.H):                      # brushed streaks
            if cv.rnd.random() < 0.35:
                f = cv.rnd.choice((0.92, 1.07))
                for x in range(cv.W):
                    if cv.rnd.random() < 0.7: cv.px(x, y, mul(cv.get(x,y), f))
        _edges(cv, edge, ao)
        if rivets and cv.W >= 10 and cv.H >= 10:
            for (x,y) in ((2,2),(cv.W-3,2),(2,cv.H-3),(cv.W-3,cv.H-3)):
                cv.px(x,y,mul(col,1.35)); cv.px(x+1,y+1,mul(col,0.6))
    return m
def netherite(col=hexc("443F44"), edge=0.72):
    def m(cv):
        _noise(cv, col, 0.05, speck=0.10, speck_amp=0.15)
        p = cv.ppu
        for y in range(0, cv.H, max(2, p*2)):      # plated bands
            for x in range(cv.W): cv.px(x, y, mul(col, 0.72))
        for _ in range(cv.W*cv.H//40):
            x, y = cv.rnd.randrange(cv.W), cv.rnd.randrange(cv.H); cv.px(x, y, mul(hexc("5B4A5E"), 1.0))
        _edges(cv, edge, 0.12)
    return m
def planks(col, plank=4.0, horizontal=True, edge=0.8):
    def m(cv):
        _noise(cv, col, 0.04)
        p = cv.ppu; vertical = (not horizontal) and cv.face not in ("up","down")
        span = cv.W if vertical else cv.H
        step = max(2, int(plank*p))
        for i in range(0, span, step):            # plank seams
            for j in range(cv.H if vertical else cv.W):
                if vertical: cv.px(i, j, mul(col, 0.62))
                else: cv.px(j, i, mul(col, 0.62))
        for _ in range(cv.W*cv.H//30):            # grain streaks
            x, y = cv.rnd.randrange(cv.W), cv.rnd.randrange(cv.H); L = cv.rnd.randint(2, 6)
            for k in range(L):
                if vertical: cv.px(x, y+k, mul(col, 0.86))
                else: cv.px(x+k, y, mul(col, 0.86))
        _edges(cv, edge, 0.08)
    return m
def stone(col=hexc("8A8A8A")):
    def m(cv):
        _noise(cv, col, 0.10, speck=0.25, speck_amp=0.2)
        for _ in range(cv.W*cv.H//25):             # cobble cracks
            x, y = cv.rnd.randrange(cv.W), cv.rnd.randrange(cv.H)
            for k in range(cv.rnd.randint(2,5)):
                cv.px(x+k, y + (k%2), mul(col, 0.55))
        _edges(cv, 0.7, 0.15)
    return m
def glow(col, edge=0.9):
    def m(cv):
        _noise(cv, col, 0.02)
        a = np.array(cv.img).astype(float); H, W = a.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]; d = np.minimum(np.minimum(xx, W-1-xx), np.minimum(yy, H-1-yy))
        f = np.clip(0.8 + d/ max(1, min(W,H)/2) * 0.35, 0.8, 1.15)
        a[:,:,:3] *= f[:,:,None]
        cv.img.paste(Image.fromarray(np.clip(a,0,255).astype(np.uint8), "RGBA"), (0,0))
        _edges(cv, edge, 0)
    return m
def spots(base_mat, spot_col, density=0.06, size=(2,4)):
    """overlay organic blobs (cow patches)"""
    def m(cv):
        base_mat(cv)
        p = cv.ppu
        for _ in range(max(1, int(cv.wu*cv.hu*density/4))):
            cx, cy = cv.rnd.uniform(0, cv.wu), cv.rnd.uniform(0, cv.hu)
            r = cv.rnd.uniform(*size)/2
            for k in range(5):
                ox, oy = cv.rnd.uniform(-r, r), cv.rnd.uniform(-r*0.7, r*0.7); rr = r*cv.rnd.uniform(0.5, 0.9)
                cv.d.ellipse([ (cx+ox-rr)*p, (cy+oy-rr)*p, (cx+ox+rr)*p, (cy+oy+rr)*p ], fill=mul(spot_col, cv.rnd.uniform(0.95,1.08)))
    return m
def flat(col):
    """single flat colour; every face using it shares one 8x8 atlas cell (saves texture space)"""
    def m(cv): cv.img.paste(Image.new("RGBA", (cv.W, cv.H), tuple(col[:3]) + (255,)), (0, 0))
    m.flat = tuple(col[:3])
    return m
def emissive(mat):
    """mark a material as emissive: previews draw it unshaded (and with bloom if render(bloom=...)).
    In game, pair it with a MEG4 glowing/emissive setup of your own."""
    mat.emissive = True
    return mat
def with_detail(mat, detail, faces=("north",)):
    """paint material, then detail(cv) on the given faces"""
    def m(cv):
        mat(cv)
        if cv.face in faces: detail(cv)
    return m

# ======================================================================= model
class Bone:
    def __init__(self, name, origin, rotation=(0,0,0), parent=None):
        self.name, self.origin, self.rotation, self.parent = name, list(origin), list(rotation), parent
        self.uuid = U(); self.children = []
        if parent: parent.children.append(self)

class Cube:
    def __init__(self, name, frm, to, bone, mat, rot=None, faces=None):
        self.name, self.frm, self.to, self.bone, self.mat, self.rot = name, list(frm), list(to), bone, mat, rot
        self.faces = faces or FACES
        self.uuid = U(); self.uv = {}; self.seam = (); self.noedge = (); bone.children.append(self)
        self.rot3 = None; self.pivot = None      # imported cubes: full (x, y, z) rotation about `pivot`
    def size(self): return [self.to[i]-self.frm[i] for i in range(3)]
    def rot_vec(self):
        """cube rotation as (x, y, z) degrees, or None"""
        if self.rot3 is not None and any(self.rot3): return list(self.rot3)
        if self.rot:
            r = [0, 0, 0]; r["xyz".index(self.rot[0])] = self.rot[1]; return r
        return None
    def rot_matrix(self):
        """4x4 rotation of the cube about its pivot (its centre unless imported with another origin)"""
        r = self.rot_vec()
        if r is None: return np.eye(4)
        piv = self.pivot if self.pivot is not None else [(self.frm[i]+self.to[i])/2 for i in range(3)]
        return _about(piv, _rot(r))
    def face_wh(self, f):
        dx,dy,dz = self.size()
        return {"north":(dx,dy),"south":(dx,dy),"east":(dz,dy),"west":(dz,dy),"up":(dx,dz),"down":(dx,dz)}[f]

class Model:
    def __init__(self, name, ppu=4, seed=0):
        self.name, self.ppu = name, ppu; self.rnd = random.Random(seed)
        self.root = Bone("root", (0,0,0)); self.cubes = []; self.anims = []
        self.tex = 64; self.img = None
    def bone(self, name, origin, parent=None, rotation=(0,0,0)):
        return Bone(name, origin, rotation, parent or self.root)
    def cube(self, bone, frm, to, mat, name=None, rot=None, faces=None):
        frm, to = [min(a,b) for a,b in zip(frm,to)], [max(a,b) for a,b in zip(frm,to)]
        c = Cube(name or bone.name, frm, to, bone, mat, rot, faces); self.cubes.append(c); return c
    def box(self, bone, center, size, mat, name=None, rot=None, faces=None):
        frm = [center[i]-size[i]/2 for i in range(3)]; to = [center[i]+size[i]/2 for i in range(3)]
        return self.cube(bone, frm, to, mat, name, rot, faces)
    def ybox(self, bone, center, size, angle, mat, name=None):
        """box rotated around Y by any multiple of 22.5 (folds into ±45 by swapping X/Z)"""
        a = ((angle + 45) % 90) - 45
        swap = (round((angle - a) / 90) % 2) == 1
        sx, sy, sz = size
        if swap: sx, sz = sz, sx
        return self.box(bone, center, (sx, sy, sz), mat, name, rot=("y", a) if a else None)
    def prism(self, bone, center, w, h, mat, sides=8, name=None, d=None, edges=True):
        """octagonal (8) or 16-gon (16) prism around Y; w = flat-to-flat width (d = depth for ovals).
        Octagon = 4 'spokes' (long x side-length boxes at 0/90/45/135): their union is a true octagon.
        Each spoke is a little shorter than the previous one (ZG steps) so overlapping caps never
        share a plane (no z-fighting in game). 16-gon = octagon core + 8 thin spokes for the rim."""
        d = d if d is not None else w
        x, y, z = center
        t8 = math.tan(math.radians(22.5)); cubes = []
        def octa(W, D, lvl0, g):
            """4 spokes, 4 cap levels (needs h >= 2*(lvl0+3)*g)"""
            diag = math.sqrt((W*W + D*D)/2)
            for k, (a, sx, sz) in enumerate(((0, W, D*t8*1.02), (0, W*t8*1.02, D), (45, diag, diag*t8*1.02), (-45, diag, diag*t8*1.02))):
                hh = h - 2*(lvl0 + k)*g
                cubes.append(self.ybox(bone, (x, y, z), (sx, hh, sz), a, mat, name))
            return lvl0 + 4
        def octa_flat(W, D, lvl0, g):
            """regular octagon as a chamfered box: only 2 cap levels (for thin discs)"""
            c = min(W, D)*(1 - t8)/2
            for cb in self.cbox(bone, (x, y - 0, z), (W, h - 2*lvl0*g, D), c, mat, name, gap=g): cubes.append(cb)
            return lvl0 + 3
        GMIN = 0.04
        if sides == 16 and h >= 14*GMIN:
            c22 = math.cos(math.radians(22.5)); t16 = math.tan(math.radians(11.25))
            g = min(ZG, h/14.0); nxt = octa(w*c22, d*c22, 0, g)
            for k in range(8):
                a = k*22.5; r = math.radians(a)
                long = math.hypot(w*math.cos(r), d*math.sin(r))
                hh = h - 2*(nxt + k % 2)*g
                cubes.append(self.ybox(bone, (x, y, z), (long, hh, long*t16*1.06), a, mat, name))
        elif h >= 10*GMIN:
            octa(w, d, 0, min(ZG, h/10.0))
        elif h >= 0.24:
            octa_flat(w, d, 0, max(0.04, min(ZG, h/8.0)))
        else:
            cubes.append(self.box(bone, (x, y, z), (w*0.92, h, d*0.92), mat, name))
        for c in cubes:
            c.seam = ("up", "down")
            sx_, _, sz_ = c.size()
            c.noedge = ("north", "south") if sx_ > sz_ * 1.5 else ("east", "west") if sz_ > sx_ * 1.5 else ()
            if not edges: c.noedge = FACES
        return cubes
    def _axis_octa(self, bone, center, w, length, mat, name, axis):
        """octagonal prism lying along X or Z (same spoke trick as prism, caps stepped)"""
        t8 = math.tan(math.radians(22.5)); g = min(ZG, length/10.0); a = w*t8*1.02
        rot_axis = "x" if axis == "x" else "z"; cubes = []
        for k, (ang, s1, s2) in enumerate(((0, w, a), (0, a, w), (45, w, a), (-45, w, a))):
            L = length - 2*k*g
            size = (L, s1, s2) if axis == "x" else (s1, s2, L)
            cubes.append(self.box(bone, center, size, mat, name, rot=(rot_axis, ang) if ang else None))
        for c in cubes:
            c.seam = ("east", "west") if axis == "x" else ("north", "south")
            sz_ = c.size()
            if axis == "x": c.noedge = ("up", "down") if sz_[2] > sz_[1]*1.5 else ("north", "south") if sz_[1] > sz_[2]*1.5 else ()
            else: c.noedge = ("east", "west") if sz_[1] > sz_[0]*1.5 else ("up", "down") if sz_[0] > sz_[1]*1.5 else ()
        return cubes
    def xprism(self, bone, center, w, length, mat, name=None):
        """octagonal prism along X (cylinder lying sideways)"""
        return self._axis_octa(bone, center, w, length, mat, name, "x")
    def zprism(self, bone, center, w, length, mat, name=None):
        return self._axis_octa(bone, center, w, length, mat, name, "z")
    def ring_y(self, bone, center, radius, seg_len, thick, mat, n=16, gap=0.0, name="ring"):
        g = min(ZG, thick/8.0)
        for i in range(n):
            a = i * 360 / n
            r = math.radians(a)
            cx, cz = center[0] + radius*math.cos(r), center[2] + radius*math.sin(r)
            th = thick - (2*g if i % 2 else 0)            # alternate thickness: joints never coplanar
            self.ybox(bone, (cx, center[1], cz), (th, th, seg_len*(1-gap)), -a, mat, name)
    def hitbox(self, width, height, eye):
        b = self.bone("hitbox", (0, eye, 0))
        self.cube(b, (-width/2, 0, -width/2), (width/2, height, width/2), concrete(hexc("FFFFFF")), "hitbox")

    # ------------------------------------------------------------ atlas
    def _pack(self):
        if getattr(self, "source", None) is not None: return     # imported model: keeps its own textures
        p = self.ppu
        rects = []
        flats = {}                                   # flat-colour materials (mat.flat): every face shares one 8x8 cell
        for c in self.cubes:
            for f in FACES:
                mt = c.mat.get(f, c.mat.get("all")) if isinstance(c.mat, dict) else c.mat
                if getattr(mt, "flat", None) is not None:
                    flats.setdefault(id(mt), (mt, []))[1].append((c, f)); continue
                w, h = c.face_wh(f)
                rects.append((max(1, math.ceil(h*p-1e-6)), max(1, math.ceil(w*p-1e-6)), c, f))
        for k, (mt, lst) in flats.items():
            rects.append((8, 8, None, k))
        rects.sort(key=lambda r: (-r[0], -r[1]))
        area = sum(r[0]*r[1] for r in rects)
        size = 64
        while size*size < area*1.15: size *= 2
        while True:
            x = y = rowh = 0; placed = []; ok = True
            for ph, pw, c, f in rects:
                if pw > size: ok = False; break
                if x + pw > size: x = 0; y += rowh; rowh = 0
                placed.append((x, y, pw, ph, c, f)); x += pw; rowh = max(rowh, ph)
            if ok and y + rowh <= size: break
            size *= 2
        self.tex = size; self.img = Image.new("RGBA", (size, size), (0,0,0,0))
        for (x, y, pw, ph, c, f) in placed:
            if c is None:                            # shared flat cell: UV = its 4x4 centre (no bleeding at mipmaps)
                mt, lst = flats[f]
                self.img.paste(Image.new("RGBA", (8, 8), tuple(mt.flat[:3]) + (255,)), (x, y))
                for cc, ff in lst: cc.uv[ff] = (x + 2, y + 2, 4, 4)
                continue
            c.uv[f] = (x, y, pw, ph)
            region = Image.new("RGBA", (pw, ph), (0,0,0,255))
            wu, hu = c.face_wh(f)
            cv = Canvas(region, f, wu, hu, p, self.rnd)
            cv.noedge = (f in c.seam) or (f in c.noedge)        # composite caps / step strips: no dark frame
            cv.cube, cv.model = c, self                          # world-space materials need the cube
            mat = c.mat.get(f, c.mat.get("all")) if isinstance(c.mat, dict) else c.mat
            mat(cv)
            self.img.paste(region, (x, y))

    def anim(self, name, length, tracks, loop="loop", interp="linear"):
        animators = {}
        for b, chans in tracks.items():
            kfs = []
            for ch, pts in chans.items():
                for t, v in pts:
                    kfs.append({"channel": ch, "data_points": [{"x": str(v[0]), "y": str(v[1]), "z": str(v[2])}],
                                "uuid": U(), "time": t, "color": -1, "interpolation": interp})
            animators[b.uuid] = {"name": b.name, "type": "bone", "keyframes": kfs}
        self.anims.append({"uuid": U(), "name": name, "loop": loop, "override": False, "length": length,
                           "snapping": 20, "selected": False, "anim_time_update": "", "blend_weight": "",
                           "start_delay": "", "loop_delay": "", "animators": animators})

    def export(self, path):
        if getattr(self, "source", None) is not None:
            from .bbio import save_bbmodel
            return save_bbmodel(self, path)
        self._pack()
        sc = self.tex / self.tex
        els = []
        for c in self.cubes:
            faces = {}
            for f in FACES:
                x, y, pw, ph = c.uv[f]
                faces[f] = {"uv": [x, y, x+pw, y+ph], "texture": 0}
            center = [(c.frm[i]+c.to[i])/2 for i in range(3)]
            e = {"name": c.name, "type": "cube", "uuid": c.uuid, "from": c.frm, "to": c.to, "origin": center,
                 "faces": faces, "box_uv": False, "rescale": False, "color": 0}
            if c.rot:
                r = [0,0,0]; r["xyz".index(c.rot[0])] = c.rot[1]; e["rotation"] = r
            els.append(e)
        def ol(b):
            return {"name": b.name, "origin": b.origin, "rotation": b.rotation, "uuid": b.uuid, "export": True,
                    "isOpen": False, "visibility": True,
                    "children": [ol(ch) if isinstance(ch, Bone) else ch.uuid for ch in b.children]}
        buf = io.BytesIO(); self.img.save(buf, "PNG")
        d = {"meta": {"format_version": "4.10", "model_format": "free", "box_uv": False},
             "name": self.name, "model_identifier": "", "visible_box": [1,1,0], "variable_placeholders": "",
             "variable_placeholder_buttons": [], "timeline_setups": [], "unhandled_root_fields": {},
             "resolution": {"width": self.tex, "height": self.tex},
             "elements": els, "outliner": [ol(self.root)],
             "textures": [{"path": "", "name": self.name+".png", "folder": "", "namespace": "", "id": "0",
                           "width": self.tex, "height": self.tex, "uv_width": self.tex, "uv_height": self.tex,
                           "particle": False, "render_mode": "default", "render_sides": "auto", "frame_time": 1,
                           "frame_order_type": "loop", "frame_order": "", "frame_interpolate": False,
                           "visible": True, "internal": True, "saved": True, "uuid": U(),
                           "source": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}],
             "animations": self.anims}
        with open(path, "w", encoding="utf-8") as fh: json.dump(d, fh)
        return path

    # ------------------------------------------------------------ preview (z-buffer)
    def _bone_mat(self, b, pose=None):
        chain = []
        while b: chain.append(b); b = b.parent
        M = np.eye(4)
        for bb in reversed(chain):
            p = (pose or {}).get(bb.uuid, {})
            r = np.array(bb.rotation, float)
            if "rotation" in p:
                ar = p["rotation"]; r = r + np.array([-ar[0], -ar[1], ar[2]])   # Blockbench anim convention
            T = np.eye(4)
            if "position" in p:
                ap = p["position"]; T[:3, 3] = [-ap[0], ap[1], ap[2]]
            S = np.eye(4)
            if "scale" in p:
                S = _about(bb.origin, np.diag(p["scale"]))
            M = M @ T @ _about(bb.origin, _rot(r)) @ S
        return M
    def sample(self, anim_name, t):
        """pose dict for an animation at time t (linear interpolation)"""
        a = [x for x in self.anims if x["name"] == anim_name][0]
        pose = {}
        for uid, an in a["animators"].items():
            for ch in ("rotation", "position", "scale"):
                k = sorted([(kf["time"], [float(kf["data_points"][0][c]) for c in "xyz"]) for kf in an["keyframes"] if kf["channel"] == ch])
                if not k: continue
                if t <= k[0][0]: v = k[0][1]
                elif t >= k[-1][0]: v = k[-1][1]
                else:
                    for (t0, v0), (t1, v1) in zip(k, k[1:]):
                        if t0 <= t <= t1:
                            f = (t - t0) / (t1 - t0); v = [v0[i] + (v1[i]-v0[i])*f for i in range(3)]; break
                pose.setdefault(uid, {})[ch] = v
        return pose
    def render(self, yaw=-25, pitch=12, scale=10, size=(420,520), ss=2, center=(0, 17, -2), bg=(36,38,44), pose=None, bloom=0.0):
        W, H = size[0]*ss, size[1]*ss
        col = np.zeros((H, W, 3), float); col[:] = bg
        zb = np.full((H, W), np.inf)
        em = np.zeros((H, W), bool)                  # pixels drawn by emissive materials (mat.emissive): no shading, bloom
        Rv = _rot((-pitch, 0, 0)) @ _rot((0, yaw, 0))
        tex = np.array(self.img).astype(float)
        L = np.array([0.35, 0.85, -0.45]); L /= np.linalg.norm(L)
        mats = {}                                    # world matrix of each bone, computed once per frame
        for c in self.cubes:
            if _skip_bone(c.bone): continue
            M = mats.get(id(c.bone))
            if M is None:
                M = mats[id(c.bone)] = self._bone_mat(c.bone, pose)
            if abs(np.linalg.det(M[:3,:3])) < 1e-12: continue   # hidden bone (scale 0): not visible
            if c.rot or c.rot3 is not None:
                M = M @ c.rot_matrix()
            x0,y0,z0 = c.frm; x1,y1,z1 = c.to
            for f in FACES:
                uvf = c.uv.get(f)
                if uvf is None: continue                 # imported face without texture
                ux, uy, pw, ph = uvf[:4]; frot = uvf[4] if len(uvf) > 4 else 0
                if f=="north": a=(x1,y1,z0); du=(x0-x1,0,0); dv=(0,y0-y1,0); n=(0,0,-1)
                if f=="south": a=(x0,y1,z1); du=(x1-x0,0,0); dv=(0,y0-y1,0); n=(0,0,1)
                if f=="east":  a=(x1,y1,z1); du=(0,0,z0-z1); dv=(0,y0-y1,0); n=(1,0,0)
                if f=="west":  a=(x0,y1,z0); du=(0,0,z1-z0); dv=(0,y0-y1,0); n=(-1,0,0)
                if f=="up":    a=(x0,y1,z0); du=(x1-x0,0,0); dv=(0,0,z1-z0); n=(0,1,0)
                if f=="down":  a=(x0,y0,z1); du=(x1-x0,0,0); dv=(0,0,z0-z1); n=(0,-1,0)
                nw = M[:3,:3] @ np.array(n, float); nv = Rv @ nw
                if nv[2] >= 0: continue
                light = 0.5 + 0.55*max(0.0, float(np.dot(nw, L))) + 0.1*max(0.0, nw[1])
                mt = c.mat.get(f, c.mat.get("all")) if isinstance(c.mat, dict) else c.mat
                emis = bool(getattr(mt, "emissive", False))
                if emis: light = 1.0
                def proj(p):
                    w = (M @ np.append(np.array(p, float) - 0, 1))[:3] - np.array(center, float)
                    v = Rv @ w
                    return np.array([W/2 - v[0]*scale*ss, H/2 - v[1]*scale*ss, v[2]])
                P0 = proj(a); PU = proj(np.array(a)+np.array(du)) - P0; PV = proj(np.array(a)+np.array(dv)) - P0
                A = np.array([[PU[0], PV[0]], [PU[1], PV[1]]])
                if abs(np.linalg.det(A)) < 1e-9: continue
                Ai = np.linalg.inv(A)
                corners = [P0, P0+PU, P0+PV, P0+PU+PV]
                xs = [p[0] for p in corners]; ys = [p[1] for p in corners]
                bx0, bx1 = max(0, int(min(xs))), min(W-1, int(max(xs))+1)
                by0, by1 = max(0, int(min(ys))), min(H-1, int(max(ys))+1)
                if bx1 < bx0 or by1 < by0: continue
                # only the pixels the face covers (not its whole bounding box): much faster for big or diagonal faces
                dx = np.arange(bx0, bx1+1, dtype=np.float32) + 0.5 - P0[0]
                dy = np.arange(by0, by1+1, dtype=np.float32)[:, None] + 0.5 - P0[1]
                s = Ai[0,0]*dx + Ai[0,1]*dy; t = Ai[1,0]*dx + Ai[1,1]*dy
                m = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
                iy, ix = np.nonzero(m)
                if not iy.size: continue
                s = s[iy, ix]; t = t[iy, ix]
                z = P0[2] + s*PU[2] + t*PV[2]
                if frot == 90: s, t = t, 1 - s
                elif frot == 180: s, t = 1 - s, 1 - t
                elif frot == 270: s, t = 1 - t, s
                tu = np.clip(np.floor(ux + s*pw), math.floor(min(ux, ux+pw)), max(math.floor(min(ux, ux+pw)), math.ceil(max(ux, ux+pw))-1))
                tv = np.clip(np.floor(uy + t*ph), math.floor(min(uy, uy+ph)), max(math.floor(min(uy, uy+ph)), math.ceil(max(uy, uy+ph))-1))
                tu = np.clip(tu, 0, tex.shape[1]-1).astype(int); tv = np.clip(tv, 0, tex.shape[0]-1).astype(int)
                texel = tex[tv, tu]
                gy = iy + by0; gx = ix + bx0
                ok = (texel[:, 3] > 10) & (z < zb[gy, gx])
                gy, gx = gy[ok], gx[ok]
                zb[gy, gx] = z[ok]
                col[gy, gx] = np.clip(texel[ok, :3]*light, 0, 255)
                em[gy, gx] = emis
        if bloom and em.any():
            from PIL import ImageFilter
            g = np.where(em[:, :, None], col, 0).astype(np.uint8)
            gi = Image.fromarray(g, "RGB")
            halo = np.zeros_like(col)
            for rad, w in ((3*ss, 0.6), (9*ss, 0.5), (22*ss, 0.45)):
                halo += np.array(gi.filter(ImageFilter.GaussianBlur(rad)), float) * w
            col = np.clip(col + halo * bloom, 0, 255)
        img = Image.fromarray(col.astype(np.uint8), "RGB").resize(size, Image.LANCZOS)
        return img

def _rot(r):
    x, y, z = [math.radians(v) for v in r]
    Rx = np.array([[1,0,0],[0,math.cos(x),-math.sin(x)],[0,math.sin(x),math.cos(x)]])
    Ry = np.array([[math.cos(y),0,math.sin(y)],[0,1,0],[-math.sin(y),0,math.cos(y)]])
    Rz = np.array([[math.cos(z),-math.sin(z),0],[math.sin(z),math.cos(z),0],[0,0,1]])
    return Rz @ Ry @ Rx
def _about(o, R):
    T = np.eye(4); T[:3,:3] = R; o = np.array(o, float); T[:3,3] = o - R @ o; return T

def _zbox(self, bone, center, size, angle, mat, name=None):
    """box rotated around Z by any multiple of 22.5 (folds into ±45 by swapping X/Y)"""
    a = ((angle + 45) % 90) - 45
    swap = (round((angle - a) / 90) % 2) == 1
    sx, sy, sz = size
    if swap: sx, sy = sy, sx
    return self.box(bone, center, (sx, sy, sz), mat, name, rot=("z", a) if a else None)
Model.zbox = _zbox

def _ring_z(self, bone, center, radius, seg_len, thick, mat, n=8, name="hoop", depth=None):
    dep = depth or thick; g = min(ZG, dep/8.0)
    for i in range(n):
        a = i * 360 / n; r = math.radians(a)
        cx, cy = center[0] + radius*math.cos(r), center[1] + radius*math.sin(r)
        dd = dep - (2*g if i % 2 else 0)
        th = thick - (2*g if i % 2 else 0)
        self.zbox(bone, (cx, cy, center[2]), (seg_len, th, dd), a + 90, mat, name)
Model.ring_z = _ring_z

# 3x5 pixel font
FONT = {
 "A": ["010","101","111","101","101"], "B": ["110","101","110","101","110"], "C": ["011","100","100","100","011"],
 "D": ["110","101","101","101","110"], "E": ["111","100","110","100","111"], "F": ["111","100","110","100","100"],
 "G": ["011","100","101","101","011"], "H": ["101","101","111","101","101"], "I": ["111","010","010","010","111"],
 "J": ["001","001","001","101","010"], "K": ["101","101","110","101","101"], "L": ["100","100","100","100","111"],
 "M": ["101","111","111","101","101"], "N": ["101","111","111","111","101"], "O": ["010","101","101","101","010"],
 "P": ["110","101","110","100","100"], "R": ["110","101","110","101","101"], "S": ["011","100","010","001","110"],
 "T": ["111","010","010","010","010"], "U": ["101","101","101","101","111"], "V": ["101","101","101","101","010"],
 "Y": ["101","101","010","010","010"], "Z": ["111","001","010","100","111"], "$": ["011","110","010","011","110"],
 "!": ["010","010","010","000","010"], " ": ["000","000","000","000","000"], "0": ["111","101","101","101","111"],
 "1": ["010","110","010","010","111"], "2": ["110","001","010","100","111"], "3": ["110","001","010","001","110"],
 "Q": ["010","101","101","110","011"], "W": ["101","101","111","111","101"], "X": ["101","101","010","101","101"],
 "?": ["110","001","010","000","010"], "¿": ["010","000","010","100","011"], "¡": ["010","000","010","010","010"],
 "4": ["101","101","111","001","001"], "5": ["111","100","110","001","110"], "6": ["011","100","110","101","010"],
 "7": ["111","001","010","010","010"], "8": ["010","101","010","101","010"], "9": ["010","101","011","001","110"],
 ".": ["000","000","000","000","010"], ",": ["000","000","000","010","100"], "-": ["000","000","111","000","000"],
 "Á": ["010","101","111","101","101"], "É": ["111","100","110","100","111"], "Í": ["111","010","010","010","111"],
 "Ó": ["010","101","101","101","010"], "Ú": ["101","101","101","101","111"], "Ñ": ["111","000","110","101","101"],
}
def text_px(cv, text, cx_px, y_px, col, scale=1, shadow=None):
    """draw text centered at cx_px (pixels), top y_px"""
    w = len(text)*4*scale - scale
    x = int(cx_px - w/2)
    for ch in text:
        g = FONT.get(ch.upper(), FONT[" "])
        for r, row in enumerate(g):
            for c, bit in enumerate(row):
                if bit == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            if shadow: cv.px(x+c*scale+dx+1, y_px+r*scale+dy+1, shadow)
                            cv.px(x+c*scale+dx, y_px+r*scale+dy, col)
        x += 4*scale

def _shift(self, bone, d):
    """move a bone subtree (pivots + cubes) by d"""
    def rec(b):
        b.origin = [b.origin[i] + d[i] for i in range(3)]
        for ch in b.children:
            if isinstance(ch, Bone): rec(ch)
            else:
                ch.frm = [ch.frm[i] + d[i] for i in range(3)]; ch.to = [ch.to[i] + d[i] for i in range(3)]
    rec(bone)
Model.shift = _shift

def _cbox(self, bone, center, size, c, mat, name=None, faces_mat=None, gap=None):
    """box with chamfered vertical edges (rounded look from above).
    center slab (full depth) + 2 side slabs (touching, not overlapping) + 4 diagonal corner pillars
    that are a hair shorter, so no two caps share a plane (no z-fighting)."""
    w, h, d = size; x, y, z = center
    fm = faces_mat or mat
    if c <= 0.01:
        return [self.box(bone, center, size, fm, name)]
    c = min(c, w/2 - 0.05, d/2 - 0.05)
    g = gap if gap is not None else max(0.04, min(ZG, h/8.0)) if h >= 0.4 else h/8.0
    out = [self.box(bone, center, (w-2*c, h, d), fm, name)]
    out[0].noedge = ("east", "west")
    for sx in (-1, 1):
        out.append(self.box(bone, (x + sx*(w/2 - c/2), y, z), (c, h, d-2*c), mat, name))
        out[-1].noedge = ("north", "south")
    s2 = c*math.sqrt(2)
    for sx in (-1, 1):
        for sz in (-1, 1):
            lvl = 1 if sx*sz > 0 else 2                       # checkerboard: neighbours never share a cap plane
            out.append(self.box(bone, (x+sx*(w/2-c), y, z+sz*(d/2-c)), (s2, h-2*lvl*g, s2), mat, name, rot=("y", 45)))
    for cb in out: cb.seam = ("up", "down")
    return out
Model.cbox = _cbox

def wave(L, amp, phase=0.0, base=(0, 0, 0), n=8):
    """loopable sine keyframes: base + amp*sin(2pi t/L + phase)"""
    out = []
    for i in range(n+1):
        t = round(L*i/n, 4)
        f = math.sin(2*math.pi*i/n + phase)
        out.append((t, tuple(round(base[k] + amp[k]*f, 4) for k in range(3))))
    return out

def blink(L, at, dur=0.16, axis_scale=(1, 0.1, 1)):
    """scale keyframes for a blink at time `at` inside a loop of length L"""
    return [(0, (1, 1, 1)), (round(at-dur/2, 3), (1, 1, 1)), (round(at, 3), axis_scale), (round(at+dur/2, 3), (1, 1, 1)), (L, (1, 1, 1))]

def _world_R(bone):
    chain = []
    while bone: chain.append(bone); bone = bone.parent
    R = np.eye(3)
    for b in reversed(chain): R = R @ _rot(b.rotation)
    return R

def _aim_bone(self, name, origin, parent, direction, roll=0.0, local=False):
    """bone whose -Z axis points along `direction` (world space, rest pose; or the parent's authoring frame if local)"""
    d = np.array(direction, float); d /= np.linalg.norm(d)
    l = d if local else _world_R(parent).T @ d
    a = math.degrees(math.asin(max(-1, min(1, l[1]))))
    t = math.degrees(math.atan2(-l[0], -l[2]))
    return self.bone(name, origin, parent, rotation=(round(a, 3), round(t, 3), roll))
Model.aim_bone = _aim_bone

def _tube(self, parent, p0, p1, thick, mat, name, bone_name=None):
    """straight square tube from p0 to p1 (own bone, any direction; points in the parent's authoring frame)"""
    p0 = np.array(p0, float); p1 = np.array(p1, float); L = float(np.linalg.norm(p1 - p0))
    b = self.aim_bone(bone_name or name, tuple(p0), parent, p1 - p0, local=True)
    self.box(b, (p0[0], p0[1], p0[2] - L/2), (thick, thick, L + thick*0.6), mat, name)
    return b
Model.tube = _tube

def check_model(m):
    """MEG4 sanity: unique bone names, single-axis cube rotations in 22.5 steps"""
    names = []
    def rec(b):
        names.append(b.name)
        for ch in b.children:
            if isinstance(ch, Bone): rec(ch)
    rec(m.root)
    dup = sorted({n for n in names if names.count(n) > 1})
    bad = []
    for c in m.cubes:
        r = c.rot_vec()
        if r is None: continue
        nz = [(ax, a) for ax, a in zip("xyz", r) if abs(a) > 1e-6]
        if len(nz) > 1 or any(abs(a) > 45 or abs(a / 22.5 - round(a / 22.5)) > 1e-6 for _, a in nz):
            bad.append((c.name, tuple(nz) if len(nz) > 1 else nz[0]))
    return dup, bad

def _limb(self, parent, p0, p1, wh, mat, name, bone_name=None, extra=0.0):
    """rectangular segment from p0 to p1 (own bone; points in the parent's authoring frame)"""
    p0 = np.array(p0, float); p1 = np.array(p1, float); L = float(np.linalg.norm(p1 - p0))
    b = self.aim_bone(bone_name or name, tuple(p0), parent, p1 - p0, local=True)
    self.box(b, (p0[0], p0[1], p0[2] - L/2), (wh[0], wh[1], L + extra), mat, name)
    return b, L
Model.limb = _limb

# ======================================================================= z-fighting
_FN = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0), "up": (0, 1, 0), "down": (0, -1, 0)}

def _cube_M(m, c):
    M = m._bone_mat(c.bone)
    if c.rot or c.rot3 is not None:
        M = M @ c.rot_matrix()
    return M

def _face_corners(c, f):
    x0, y0, z0 = c.frm; x1, y1, z1 = c.to
    return {"north": [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
            "south": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            "east":  [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)],
            "west":  [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
            "up":    [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
            "down":  [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]}[f]

def _clip(poly, a, b):
    """Sutherland-Hodgman: keep the part of poly left of edge a->b"""
    def side(p): return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i+1) % len(poly)]
        sp, sq = side(p), side(q)
        if sp >= 0: out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq); out.append((p[0] + t*(q[0]-p[0]), p[1] + t*(q[1]-p[1])))
    return out

def _area(poly):
    return 0.5*abs(sum(poly[i][0]*poly[(i+1) % len(poly)][1] - poly[(i+1) % len(poly)][0]*poly[i][1] for i in range(len(poly))))

def _ccw(poly):
    s = sum(poly[i][0]*poly[(i+1) % len(poly)][1] - poly[(i+1) % len(poly)][0]*poly[i][1] for i in range(len(poly)))
    return poly if s > 0 else poly[::-1]

def _face_visible(m, c, f):
    """False for faces that cannot flicker: no texture, or a fully transparent texture region (imported models)"""
    if getattr(m, "source", None) is None: return True
    uv = c.uv.get(f)
    if uv is None: return False
    key = ("_vis", f)
    if key not in c.__dict__:
        a = getattr(m, "_alpha", None)
        if a is None: a = m._alpha = np.array(m.img)[:, :, 3]
        x0, x1 = sorted((uv[0], uv[0] + uv[2])); y0, y1 = sorted((uv[1], uv[1] + uv[3]))
        X0, Y0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        X1, Y1 = max(X0 + 1, int(math.ceil(x1))), max(Y0 + 1, int(math.ceil(y1)))
        c.__dict__[key] = bool((a[Y0:Y1, X0:X1] > 10).any())
    return c.__dict__[key]

def zfight(m, eps=0.035, min_area=0.004, hidden_ok=True):
    """pairs of same-facing faces that are (nearly) coplanar and overlap -> z-fighting in game.
    Overlaps buried inside another cube's volume are invisible and skipped (hidden_ok)."""
    faces = []; Ms = {}
    for c in m.cubes:
        if _skip_bone(c.bone): continue
        M = _cube_M(m, c); Ms[id(c)] = (c, M, np.linalg.inv(M))
        for f in FACES:
            if not _face_visible(m, c, f): continue
            n = M[:3, :3] @ np.array(_FN[f], float)
            pts = [(M @ np.array(list(p) + [1.0]))[:3] for p in _face_corners(c, f)]
            faces.append((n, float(n @ pts[0]), pts, c, f))
    def buried(P3, skip):
        for key, (c, M, Mi) in Ms.items():
            if c in skip: continue
            ok = True
            for p in P3:
                q = (Mi @ np.append(p, 1.0))[:3]
                if not all(c.frm[i] + 0.01 < q[i] < c.to[i] - 0.01 for i in range(3)): ok = False; break
            if ok: return True
        return False
    hits = []
    order = sorted(range(len(faces)), key=lambda i: (round(faces[i][0][0], 3), round(faces[i][0][1], 3), round(faces[i][0][2], 3), faces[i][1]))
    for ii in range(len(order)):
        i = order[ii]; ni, oi, pi, ci, fi = faces[i]
        for jj in range(ii+1, len(order)):
            j = order[jj]; nj, oj, pj, cj, fj = faces[j]
            if float(ni @ nj) < 0.9995: break
            if oj - oi > eps: break
            if oj - oi < -eps: continue          # a different normal group (rounding): not coplanar
            if ci is cj: continue
            u = np.cross(ni, [0, 1, 0] if abs(ni[1]) < 0.9 else [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(ni, u)
            A = _ccw([(float(p @ u), float(p @ v)) for p in pi]); B = _ccw([(float(p @ u), float(p @ v)) for p in pj])
            P = A
            for k in range(len(B)):
                P = _clip(P, B[k], B[(k+1) % len(B)])
                if not P: break
            if P and len(P) >= 3:
                a = _area(P)
                if a <= min_area: continue
                if hidden_ok:
                    oc = (oi + oj)/2
                    cx_, cy_ = sum(p[0] for p in P)/len(P), sum(p[1] for p in P)/len(P)
                    P3 = [p[0]*u + p[1]*v + oc*ni for p in P] + [cx_*u + cy_*v + oc*ni]
                    # shrink toward the centroid a hair so touching borders don't count
                    cen = P3[-1]; P3 = [cen + (p - cen)*0.98 for p in P3]
                    if buried(P3, (ci, cj)): continue
                hits.append((ci, fi, cj, fj, round(a, 3), round(oj - oi, 3)))
    return hits

def fix_zfight(m, gap=0.06, passes=8, verbose=False):
    """push the smaller of each overlapping coplanar pair outward along its face normal"""
    total = 0
    for _ in range(passes):
        hits = zfight(m)
        if not hits: break
        moved = set()
        for ci, fi, cj, fj, a, d in hits:
            ai = np.prod([s for s in ci.face_wh(fi)]); aj = np.prod([s for s in cj.face_wh(fj)])
            c, f, other_d = (ci, fi, d) if ai <= aj else (cj, fj, -d)
            if (id(c), f) in moved: continue
            moved.add((id(c), f))
            # other_d = offset(other) - offset(c) along the shared normal; we want offset(c) >= offset(other) + gap
            push = max(0.0, other_d + gap)
            if push <= 0: continue
            ax = {"north": 2, "south": 2, "east": 0, "west": 0, "up": 1, "down": 1}[f]
            if f in ("south", "east", "up"): c.to[ax] += push
            else: c.frm[ax] -= push
            total += 1
            if verbose: print("push", c.name, f, round(push, 3))
    return total, zfight(m)


# ======================================================================= world-space materials
def _face_frame(c, f):
    """texture origin corner a, u axis du, v axis dv (cube-local, matches Blockbench UV orientation)"""
    x0, y0, z0 = c.frm; x1, y1, z1 = c.to
    if f == "north": return (x1, y1, z0), (x0-x1, 0, 0), (0, y0-y1, 0)
    if f == "south": return (x0, y1, z1), (x1-x0, 0, 0), (0, y0-y1, 0)
    if f == "east":  return (x1, y1, z1), (0, 0, z0-z1), (0, y0-y1, 0)
    if f == "west":  return (x0, y1, z0), (0, 0, z1-z0), (0, y0-y1, 0)
    if f == "up":    return (x0, y1, z0), (x1-x0, 0, 0), (0, 0, z1-z0)
    return (x0, y0, z1), (x1-x0, 0, 0), (0, 0, z0-z1)

def texel_pos(cv):
    """model-space rest position of every texel centre of this face -> (H, W, 3)"""
    c, m = cv.cube, cv.model
    M = _cube_M(m, c)
    a, du, dv = (np.array(v, float) for v in _face_frame(c, cv.face))
    u = (np.arange(cv.W) + 0.5) / cv.W; v = (np.arange(cv.H) + 0.5) / cv.H
    P = a[None, None, :] + u[None, :, None]*du[None, None, :] + v[:, None, None]*dv[None, None, :]
    return P @ M[:3, :3].T + M[:3, 3]

def face_normal(cv):
    c, m = cv.cube, cv.model
    return _cube_M(m, c)[:3, :3] @ np.array(_FN[cv.face], float)

_NZ = {}
def noise3(P, seed=0, freq=0.35, octaves=3):
    """cheap smooth 3D noise in [-1, 1] (sum of random plane waves)"""
    key = (seed, octaves)
    if key not in _NZ:
        g = np.random.default_rng(seed); waves = []
        for o in range(octaves):
            for _ in range(5):
                d = g.normal(size=3); d /= np.linalg.norm(d)
                waves.append((d * (2 ** o), g.uniform(0, 2*np.pi), 0.55 ** o))
        _NZ[key] = waves
    out = np.zeros(P.shape[:-1]); tot = 0
    for d, ph, amp in _NZ[key]:
        out += amp * np.sin((P @ d) * freq + ph); tot += amp
    return out / (tot * 0.45)

def wmat(fn, edge=0.86, ao=0.0, grain=0.03, speck=0.0):
    """world-space material: fn(P, cv) -> (H, W, 3) float colors; then grain noise + edge frame"""
    def m(cv):
        P = texel_pos(cv)
        col = np.asarray(fn(P, cv), float)
        if col.ndim == 1: col = np.broadcast_to(col[:3], P.shape).copy()
        n = cv.nrng.uniform(-grain, grain, col.shape[:2])
        if speck: n = n + (cv.nrng.random(col.shape[:2]) < speck) * cv.nrng.choice((-0.1, 0.1), col.shape[:2])
        col = np.clip(col * (1 + n[:, :, None]), 0, 255).astype(np.uint8)
        cv.img.paste(Image.fromarray(np.dstack([col, np.full(col.shape[:2], 255, np.uint8)]), "RGBA"), (0, 0))
        _edges(cv, edge, ao)
    return m

def spot_field(P, spots, wobble=0.28, seed=3):
    """<1 inside any ellipsoid spot (center, radii), boundary wobbled by 3D noise"""
    best = np.full(P.shape[:-1], 9.0)
    for c, r in spots:
        d = (P - np.array(c, float)) / np.array(r, float)
        best = np.minimum(best, np.sqrt((d*d).sum(-1)))
    return best + wobble * noise3(P, seed, freq=0.55)

def holstein_w(white, black, spots, shade=None, edge=0.88, ao=0.0, wobble=0.28):
    """white plush with organic black patches that continue across faces/cubes"""
    W_ = np.array(white[:3], float); B_ = np.array(black[:3], float)
    def fn(P, cv):
        f = spot_field(P, spots, wobble)
        col = np.where((f < 1.0)[..., None], B_, W_)
        edge_ = (f > 0.93) & (f < 1.0)                                   # soft dark rim on patches
        col = np.where(edge_[..., None], B_*1.35, col)
        col = col * (1 + 0.035*noise3(P, 11, freq=1.7))[..., None]       # plush mottling
        if shade: col = col * shade(P)[..., None]
        return col
    return wmat(fn, edge, ao, grain=0.025)

def flat_w(color, shade=None, edge=0.86, ao=0.0, mottle=0.04, grain=0.03, speck=0.0):
    C = np.array(color[:3], float)
    def fn(P, cv):
        col = np.broadcast_to(C, P.shape).copy() * (1 + mottle*noise3(P, 5, freq=1.2))[..., None]
        if shade: col = col * shade(P)[..., None]
        return col
    return wmat(fn, edge, ao, grain, speck)

def yshade(y0, y1, f0=0.82, f1=1.04):
    """vertical light falloff: f0 at y0 .. f1 at y1"""
    def s(P): return np.clip(f0 + (P[..., 1] - y0) / (y1 - y0) * (f1 - f0), min(f0, f1), max(f0, f1))
    return s

def _lathe(self, bone, profile, mat, sides=16, x=0.0, z=0.0, overlap=0.3, name=None, edges=True):
    """stack of prisms: profile = [(y0, y1, w, d, dz), ...] bottom->top; neighbours overlap a little
    (never two layers with the same width/depth -> no coplanar sides)"""
    out = []
    for i, (y0, y1, w, d, dz) in enumerate(profile):
        lo = y0 - (overlap/2 if i > 0 else 0); hi = y1 + (overlap/2 if i < len(profile)-1 else 0)
        out += self.prism(bone, (x, (lo+hi)/2, z + dz), w, hi-lo, mat, sides=sides, name=name, d=d, edges=edges)
    return out
Model.lathe = _lathe

# ======================================================================= bones in world terms
def euler_zyx(R):
    """Blockbench group Euler (x, y, z) degrees with R = Rz @ Ry @ Rx"""
    y = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
    x = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    z = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return (round(x, 4), round(y, 4), round(z, 4))

def _to_auth(self, parent, pw):
    """world (rest pose) point -> authoring coordinates of a cube/pivot placed under `parent`"""
    M = self._bone_mat(parent)
    return tuple(float(v) for v in (np.linalg.inv(M) @ np.append(np.array(pw, float), 1.0))[:3])
Model.to_auth = _to_auth

def _anchor(self, name, pw, parent, tilt=(0, 0, 0)):
    """child bone pinned at WORLD point pw whose cubes are authored in world axes:
    author a cube at o + world_offset  (o is returned); optional world-space tilt (Euler) about pw"""
    o = np.array(self.to_auth(parent, pw))
    b = self.bone(name, tuple(o), parent, rotation=euler_zyx(_world_R(parent).T @ _rot(tilt)))
    return b, o
Model.anchor = _anchor

def _limbw(self, parent, p0, p1, w, mat, name, bone_name=None, extra=0.0, d=None, box=False):
    """limb segment between WORLD points p0 -> p1: own bone (pivot p0) + octagonal tube (or box)"""
    o = np.array(self.to_auth(parent, p0))
    dw = np.array(p1, float) - np.array(p0, float); L = float(np.linalg.norm(dw))
    b = self.aim_bone(bone_name or name, tuple(o), parent, dw)
    c = (o[0], o[1], o[2] - L/2)
    if box: self.box(b, c, (w, d or w, L + extra), mat, name)
    else: self.zprism(b, c, w, L + extra, mat, name)
    return b, o, L
Model.limbw = _limbw

def front_z(profile, y, x=0.0, z=0.0, side=-1):
    """z of the lathe surface (front: side=-1 / back: +1) at height y (approx, at x=0)"""
    for (y0, y1, w, d, dz) in profile:
        if y0 <= y <= y1: return z + dz + side*d/2
    return None

def _rbox(self, bone, center, size, c, mat, axis="y", name=None, faces_mat=None, gap=None):
    """box whose 4 edges parallel to `axis` are chamfered (45 deg corner pillars, checkerboard-stepped
    lengths so no two end caps share a plane). size is (sx, sy, sz) in model axes."""
    A = "xyz".index(axis); P, Q = [i for i in range(3) if i != A]
    fm = faces_mat or mat
    size = list(size); ctr = list(center)
    c = min(c, size[P]/2 - 0.05, size[Q]/2 - 0.05)
    if c <= 0.02: return [self.box(bone, center, size, fm, name)]
    g = gap if gap is not None else (max(0.04, min(ZG, size[A]/8.0)) if size[A] >= 0.4 else size[A]/8.0)
    caps = {0: ("east", "west"), 1: ("up", "down"), 2: ("north", "south")}
    out = []
    s = list(size); s[P] = size[P] - 2*c
    b = self.box(bone, ctr, s, fm, name); b.noedge = caps[P]; out.append(b)
    for sp in (-1, 1):
        s = list(size); s[P] = c; s[Q] = size[Q] - 2*c
        cc = list(ctr); cc[P] += sp*(size[P]/2 - c/2)
        b = self.box(bone, cc, s, mat, name); b.noedge = caps[Q]; out.append(b)
    s2 = c*math.sqrt(2)
    for sp in (-1, 1):
        for sq in (-1, 1):
            lvl = 1 if sp*sq > 0 else 2
            s = [0, 0, 0]; s[P] = s2; s[Q] = s2; s[A] = size[A] - 2*lvl*g
            cc = list(ctr); cc[P] += sp*(size[P]/2 - c); cc[Q] += sq*(size[Q]/2 - c)
            out.append(self.box(bone, cc, s, mat, name, rot=(axis, 45)))
    for b in out: b.seam = caps[A]
    return out
Model.rbox = _rbox

def _limbr(self, parent, p0, p1, wh, c, mat, name, bone_name=None, extra=0.0, roll=0.0):
    """limb segment between WORLD points p0 -> p1: own bone (pivot p0) + rounded box (w, h) cross-section"""
    o = np.array(self.to_auth(parent, p0))
    dw = np.array(p1, float) - np.array(p0, float); L = float(np.linalg.norm(dw))
    b = self.aim_bone(bone_name or name, tuple(o), parent, dw, roll=roll)
    self.rbox(b, (o[0], o[1], o[2] - L/2 + extra/2 - extra/2), (wh[0], wh[1], L + extra), c, mat, "z", name)
    return b, o, L
Model.limbr = _limbr


def seg_dist(X, Y, pts):
    """min distance from points (X, Y arrays) to a polyline"""
    best = np.full(np.shape(X), 1e9)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0; L2 = dx*dx + dy*dy or 1e-9
        t = np.clip(((X - x0)*dx + (Y - y0)*dy) / L2, 0, 1)
        best = np.minimum(best, np.hypot(X - (x0 + t*dx), Y - (y0 + t*dy)))
    return best
