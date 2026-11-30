"""Posing and animation helpers: curves, forward/inverse kinematics, planted feet and overlap checks.

Conventions (the same ones ``Model.sample`` / ``Model.render`` use):

* rotations are Blockbench *animation* degrees ``(x, y, z)`` added on top of the bone's rest rotation;
* a pose is ``{bone: {"rotation": (x, y, z), "position": (x, y, z), "scale": (x, y, z)}}`` (keys optional).
  Shorthand ``{bone: (x, y, z)}`` means rotation only. ``Model.sample`` returns poses keyed by bone uuid;
  :func:`pose_by_bone` converts them.

Typical workflow for "feet planted on the ground every frame":

1. describe each foot with :class:`Foot` (where it stands and when it steps) or :func:`walk_cycle`;
2. for each frame, call :func:`two_bone_ik` for the leg, starting from the previous frame's solution;
3. write the per-frame pose with :func:`bake` (keys are simplified afterwards, so files stay small);
4. run :func:`check_anim_overlaps` to see whether any limb goes through the body.
"""
import math
import random

import numpy as np

from .core import Bone, _about, _rot

__all__ = ["ease", "slerp", "shake", "sine", "simplify_keys", "local", "FK", "pose_by_bone", "world_point",
           "world_dir", "solve_pose", "two_bone_ik", "Foot", "walk_cycle", "bake", "cube_obb", "obb_depth",
           "obb_depths", "penetration", "pose_overlaps", "check_anim_overlaps", "group_by_prefix", "min_rotation"]


# ============================================================================================ curves
_EASE_ALIASES = {"l": "linear", "s": "smooth", "i": "in", "o": "out", "q": "quad", "b": "back"}


def ease(kind, u):
    """easing on u in [0, 1]: 'linear', 'smooth' (cosine), 'in' (cubic, accelerates: hits), 'out' (cubic,
    decelerates: arrivals), 'quad' (soft acceleration), 'back' (overshoots and settles)"""
    u = min(1.0, max(0.0, u))
    kind = _EASE_ALIASES.get(kind, kind)
    if kind == "linear": return u
    if kind == "smooth": return 0.5 - 0.5 * math.cos(math.pi * u)
    if kind == "in": return u * u * u
    if kind == "out": return 1 - (1 - u) ** 3
    if kind == "quad": return u * u
    if kind == "back": return 1 + 2.70158 * (u - 1) ** 3 + 1.70158 * (u - 1) ** 2
    raise ValueError(kind)


def _norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def slerp(a, b, u):
    """spherical interpolation between two directions"""
    a, b = _norm(a), _norm(b)
    d = float(np.clip(np.dot(a, b), -1, 1))
    if d > 0.9995:
        return _norm(a + (b - a) * u)
    om = math.acos(d)
    return (math.sin((1 - u) * om) * a + math.sin(u * om) * b) / math.sin(om)


def shake(t0, t1, amp, hz=14.0, seed=0):
    """random tremor between t0 and t1 (soft in/out): returns f(t) -> (x, y, z) offsets with amplitude ``amp``"""
    rnd = random.Random(seed)
    n = int(math.ceil((t1 - t0) * hz)) + 2
    pts = [tuple(rnd.uniform(-1, 1) * a for a in amp) for _ in range(n)]

    def f(t):
        if t < t0 or t > t1: return (0.0, 0.0, 0.0)
        x = (t - t0) * hz; i = int(x); u = x - i
        a, b = pts[i], pts[min(i + 1, n - 1)]
        env = min(1.0, (t - t0) / 0.08, (t1 - t) / 0.08)
        return tuple((p + (q - p) * u) * env for p, q in zip(a, b))
    return f


def sine(period, amp, phase=0.0):
    """f(t) -> amp * sin(2 pi t / period + phase), per axis"""
    return lambda t: tuple(a * math.sin(2 * math.pi * t / period + phase) for a in amp)


def simplify_keys(keys, tol):
    """drop keyframes [(t, (x, y, z)), ...] that linear interpolation between their neighbours already
    reproduces within ``tol``"""
    if len(keys) <= 2: return keys
    out = [keys[0]]
    i = 1
    while i < len(keys) - 1:
        t0, v0 = out[-1]
        j = i + 1
        while j < len(keys):
            t1, v1 = keys[j]
            ok = True
            for tk, vk in keys[i:j]:
                f = (tk - t0) / max(1e-9, t1 - t0)
                if any(abs(v0[c] + (v1[c] - v0[c]) * f - vk[c]) > tol for c in range(3)): ok = False; break
            if not ok: break
            j += 1
        out.append(keys[j - 1] if j - 1 > i else keys[i])
        i = (j - 1 if j - 1 > i else i) + 1
    if out[-1][0] != keys[-1][0]: out.append(keys[-1])
    return out


# ============================================================================================ forward kinematics
def _chan(p, key):
    if p is None: return None
    if isinstance(p, dict): return p.get(key)
    return p if key == "rotation" else None


def local(b, rot=None, pos=None, scale=None):
    """bone matrix relative to its parent for an animation rotation/position/scale (Blockbench convention)"""
    r = np.array(b.rotation, float)
    if rot is not None:
        r = r + np.array([-rot[0], -rot[1], rot[2]])
    M = _about(b.origin, _rot(r))
    if scale is not None:
        M = M @ _about(b.origin, np.diag(np.asarray(scale, float)))
    if pos is not None:
        T = np.eye(4); T[:3, 3] = [-pos[0], pos[1], pos[2]]
        M = T @ M
    return M


class FK:
    """world matrices of every bone for a pose (memoized). ``pose`` maps Bone -> channels (see module doc)."""
    def __init__(self, pose=None):
        self.pose, self.memo = pose or {}, {}

    def M(self, b):
        if b in self.memo: return self.memo[b]
        Mp = self.M(b.parent) if b.parent is not None else np.eye(4)
        p = self.pose.get(b)
        M = Mp @ local(b, _chan(p, "rotation"), _chan(p, "position"), _chan(p, "scale"))
        self.memo[b] = M
        return M

    def p(self, b, q):
        """world position of point q (authoring coordinates of bone b)"""
        return (self.M(b) @ np.append(np.asarray(q, float), 1.0))[:3]

    def d(self, b, v):
        """world direction of vector v (authoring axes of bone b), normalized"""
        return _norm(self.M(b)[:3, :3] @ np.asarray(v, float))


def _all_bones(m):
    out = []
    def rec(b):
        out.append(b)
        for ch in b.children:
            if isinstance(ch, Bone): rec(ch)
    rec(m.root)
    return out


def pose_by_bone(m, pose_uuid):
    """convert a pose keyed by uuid (``Model.sample``) to one keyed by Bone"""
    by = {b.uuid: b for b in _all_bones(m)}
    return {by[k]: v for k, v in pose_uuid.items() if k in by}


def _uuid_pose(pose):
    out = {}
    for b, p in pose.items():
        out[b.uuid] = dict(p) if isinstance(p, dict) else {"rotation": list(p)}
    return out


def world_point(m, bone, p_auth, pose=None):
    """world position of a point given in the bone's authoring coordinates, in a pose keyed by uuid"""
    M = m._bone_mat(bone, pose)
    return (M @ np.append(np.array(p_auth, float), 1.0))[:3]


def world_dir(m, bone, d_auth, pose=None):
    M = m._bone_mat(bone, pose)
    return _norm(M[:3, :3] @ np.array(d_auth, float))


# ============================================================================================ inverse kinematics
def solve_pose(m, variables, targets, base=None, x0=None, reg=0.002, limits=None, restarts=6, extra_cost=None, seed=3):
    """General numerical IK.

    variables: [(bone, axis 0..2), ...] animation degrees to solve.
    targets:   [(bone, point_auth, world_point, weight)] for positions, or
               [(bone, ("dir", vector_auth), world_dir, weight)] for directions.
    base:      a starting pose keyed by uuid (other bones / channels stay as given).
    extra_cost(pose_uuid) -> float lets you add penalties (e.g. :func:`penetration` of a tool in the body).
    Returns ({bone: [rx, ry, rz]}, cost).
    """
    from scipy.optimize import minimize
    base = base or {}

    def pose_of(x):
        pose = {k: {c: list(v) for c, v in d.items()} for k, d in base.items()}
        for (b, ax), val in zip(variables, x):
            pose.setdefault(b.uuid, {}).setdefault("rotation", [0.0, 0.0, 0.0])
            pose[b.uuid]["rotation"][ax] = float(val)
        return pose

    def cost(x):
        pose = pose_of(x); c = reg * float(np.sum(np.square(np.array(x) / 90.0)))
        for b, p, dst, w in targets:
            if isinstance(p, tuple) and p and p[0] == "dir":
                c += w * float(np.sum(np.square(world_dir(m, b, p[1], pose) - _norm(dst)))) * 100
            else:
                c += w * float(np.sum(np.square(world_point(m, b, p, pose) - np.array(dst, float))))
        if extra_cost is not None:
            c += float(extra_cost(pose))
        return c
    best = None
    lim = limits or [(-180, 180)] * len(variables)
    starts = [np.array(x0 if x0 is not None else [0.0] * len(variables), float)]
    rng = np.random.default_rng(seed)
    for _ in range(restarts):
        starts.append(np.array([rng.uniform(max(a, -120), min(b, 120)) if max(a, -120) < min(b, 120) else rng.uniform(a, b)
                                for a, b in lim]))
    for s0 in starts:
        s0 = np.clip(s0, [a for a, b in lim], [b for a, b in lim])
        r = minimize(cost, s0, method="Powell", bounds=lim, options={"maxiter": 6000, "xtol": 1e-3, "ftol": 1e-6})
        if best is None or r.fun < best.fun: best = r
    out = {}
    for (b, ax), val in zip(variables, best.x):
        out.setdefault(b, [0.0, 0.0, 0.0])[ax] = round(float(val), 2)
    return out, float(best.fun)


def two_bone_ik(upper, lower, end, target, parent_M, x0=None, pitch=None, rest_R=None,
                upper_bounds=((-130, 100), (-45, 45)), lower_bounds=(0, 160), end_bounds=((-120, 120), (-60, 60), (-60, 60)),
                prefer_straight=0.02):
    """Leg/arm IK: rotate ``upper`` (x, z) and ``lower`` (x, the knee/elbow) so the pivot of ``end`` (a child
    of ``lower``) reaches the world point ``target``.

    parent_M: world matrix of ``upper.parent`` this frame (e.g. ``FK(pose).M(upper.parent)``).
    x0:       previous solution (6 values: upper x, upper z, lower x, end x, y, z); pass the last frame's result
              so consecutive frames never jump between solution branches.
    pitch:    if given, also orient ``end`` (the foot): keep its rest orientation relative to ``parent_M``
              tilted by ``pitch`` degrees about X (+ = toes down). This is what keeps a foot flat on the floor
              while the hips move. ``rest_R`` overrides the reference orientation (3x3, in the parent frame).
    Returns (6 angles, error in model units). Flip the knee by starting from a different x0 (e.g. lower x
    positive vs. large). Bounds are animation degrees; adapt them to your rig (an elbow bends the other way).
    """
    from scipy.optimize import least_squares
    assert end.parent is lower and lower.parent is upper, "two_bone_ik expects upper -> lower -> end"
    x0 = np.array([-20.0, 0.0, 30.0, 0.0, 0.0, 0.0] if x0 is None else x0, float)
    q = np.append(np.asarray(end.origin, float), 1.0)
    dst = np.asarray(target, float)

    def chain(v):
        Mu = parent_M @ local(upper, (v[0], 0.0, v[1]))
        Ml = Mu @ local(lower, (v[2], 0.0, 0.0))
        return Ml

    def res(v):
        p = (chain(v) @ local(end) @ q)[:3]
        return np.concatenate([p - dst, [prefer_straight * (v[2] - x0[2]) / 10.0, 0.01 * v[1] / 10.0]])
    lo = [upper_bounds[0][0], upper_bounds[1][0], lower_bounds[0]]
    hi = [upper_bounds[0][1], upper_bounds[1][1], lower_bounds[1]]
    r = least_squares(res, np.clip(x0[:3], lo, hi), bounds=(lo, hi), xtol=1e-6, ftol=1e-8)
    v = r.x
    Ml = chain(v)
    err = float(np.linalg.norm((Ml @ local(end) @ q)[:3] - dst))
    w = x0[3:6].copy()
    if pitch is not None:
        if rest_R is None:
            # rest orientation of `end` relative to upper.parent: product of the rest local matrices
            rest_R = (local(upper) @ local(lower) @ local(end))[:3, :3]
        p = math.radians(pitch)
        Rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
        Rt = parent_M[:3, :3] @ Rx @ rest_R

        def res2(w_):
            R = (Ml @ local(end, (w_[0], w_[1], w_[2])))[:3, :3]
            return np.concatenate([(R - Rt)[:, 1], (R - Rt)[:, 2], 0.002 * np.asarray(w_) / 10.0])
        elo = [a for a, b in end_bounds]; ehi = [b for a, b in end_bounds]
        w = least_squares(res2, np.clip(w, elo, ehi), bounds=(elo, ehi), xtol=1e-6, ftol=1e-8).x
    return np.concatenate([v, w]), err


def min_rotation(a, b):
    """smallest rotation matrix taking direction a to direction b"""
    a, b = _norm(a), _norm(b)
    v = np.cross(a, b); s = float(np.linalg.norm(v)); c = float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3) if c > 0 else _rot((180.0, 0.0, 0.0))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    ang = math.atan2(s, c)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


# ============================================================================================ planted feet
class Foot:
    """A foot planted at (x, z) that only moves when it takes a step.

    ``step(t0, t1, (x, z), height, ease, y=None, pitch=0, toe=10)`` adds a step with an arc of ``height``;
    ``at(t)`` returns the ankle (x, y, z, pitch) to feed :func:`two_bone_ik`. ``ankle_y`` is the ankle height
    when the foot rests on the floor.
    """
    def __init__(self, x, z, ankle_y=0.0):
        self.x0, self.z0, self.ankle_y = x, z, ankle_y
        self.steps = []
        self.fn = None

    def step(self, t0, t1, xz, height=2.5, e="smooth", y=None, pitch=0.0, toe=10.0):
        self.steps.append((t0, t1, xz, height, e, y, pitch, toe))
        self.steps.sort(key=lambda p: p[0])
        return self

    def at(self, t):
        if self.fn is not None:
            return self.fn(t)
        x, y, z, pi = self.x0, self.ankle_y, self.z0, 0.0
        for t0, t1, (nx, nz), height, e, ny, npi, toe in self.steps:
            ny = self.ankle_y if ny is None else ny
            if t <= t0:
                break
            if t >= t1:
                x, z, y, pi = nx, nz, ny, npi
                continue
            u = (t - t0) / (t1 - t0)
            w = ease(e, u)
            arc = math.sin(math.pi * min(1.0, u * 1.08)) ** 0.85
            return (x + (nx - x) * w, y + (ny - y) * w + height * arc, z + (nz - z) * w, pi + (npi - pi) * w + toe * arc)
        return (x, y, z, pi)


def walk_cycle(L, v, swing, zc, x, ankle_y=0.0, height=3.0, vx=0.0, xc=None, toe=18.0):
    """In-place walk cycle for one foot (the server moves the entity): while planted, the foot slides back at
    speed ``v`` (+z) and ``vx`` (+x); during its ``swing`` window [a, b) of the loop of length L it flies
    forward with an arc. Returns f(t) -> (x, y, z, pitch); assign it to ``Foot.fn`` or call it directly."""
    a, b = swing
    w = (b - a) % L
    st = L - w
    xc = x if xc is None else xc

    def f(t):
        tt = (t - a) % L
        if tt < w:
            u = tt / w
            k = ease("smooth", u)
            z0, z1 = zc + v * st / 2, zc - v * st / 2
            x0, x1 = xc + vx * st / 2, xc - vx * st / 2
            arc = math.sin(math.pi * u) ** 0.8
            return (x0 + (x1 - x0) * k, ankle_y + height * arc, z0 + (z1 - z0) * k,
                    toe * math.sin(math.pi * u) - 6 * math.sin(2 * math.pi * u))
        u = (tt - w) / st
        return (xc - vx * st / 2 + vx * st * u, ankle_y, zc - v * st / 2 + v * st * u, 0.0)
    return f


# ============================================================================================ baking
def bake(m, name, length, pose_fn, fps=20, tol=0.05, loop="loop", interp="linear"):
    """Sample ``pose_fn(t) -> {bone: channels}`` every frame and write it as an animation with simplified keys.
    Use it for per-frame IK: inside pose_fn, solve the legs from the previous frame and return the pose."""
    n = max(1, int(round(length * fps)))
    keys = {}
    for i in range(n + 1):
        t = round(min(length, i / fps), 4)
        for b, p in pose_fn(t).items():
            for ch in ("rotation", "position", "scale"):
                v = _chan(p, ch)
                if v is not None:
                    keys.setdefault(b, {}).setdefault(ch, []).append((t, tuple(round(float(c), 3) for c in v)))
    tracks = {b: {ch: simplify_keys(k, tol) for ch, k in chans.items()} for b, chans in keys.items()}
    m.anim(name, length, tracks, loop=loop, interp=interp)
    return tracks


# ============================================================================================ overlaps
def cube_obb(m, c, pose=None):
    """oriented box of a cube in the world: (centre (3,), 3x3 axes with half-size in the columns).
    ``pose`` is keyed by uuid (as ``Model.sample`` returns)."""
    M = m._bone_mat(c.bone, pose)
    if c.rot or c.rot3 is not None:
        M = M @ c.rot_matrix()
    ctr = np.array([(c.frm[i] + c.to[i]) / 2 for i in range(3)] + [1.0])
    h = np.array([(c.to[i] - c.frm[i]) / 2 for i in range(3)])
    return (M @ ctr)[:3], M[:3, :3] * h


def obb_depth(A, B):
    """penetration depth of two oriented boxes (separating axis test); 0 = they don't touch"""
    ca, ea = A; cb, eb = B
    d = cb - ca
    ua = [ea[:, i] / (np.linalg.norm(ea[:, i]) + 1e-12) for i in range(3)]
    ub = [eb[:, i] / (np.linalg.norm(eb[:, i]) + 1e-12) for i in range(3)]
    axes = ua + ub
    for i in range(3):
        for j in range(3):
            x = np.cross(ua[i], ub[j]); n = np.linalg.norm(x)
            if n > 1e-6: axes.append(x / n)
    best = 1e9
    for ax in axes:
        o = float(np.sum(np.abs(ea.T @ ax))) + float(np.sum(np.abs(eb.T @ ax))) - abs(float(d @ ax))
        if o <= 0: return 0.0
        best = min(best, o)
    return best


def obb_depths(Ac, Ae, Bc, Be):
    """vectorized :func:`obb_depth` for n pairs (centres (n,3), axes (n,3,3)); fast enough inside an IK cost"""
    Ha = np.swapaxes(Ae, 1, 2); Hb = np.swapaxes(Be, 1, 2)
    Ua = Ha / (np.linalg.norm(Ha, axis=2, keepdims=True) + 1e-12)
    Ub = Hb / (np.linalg.norm(Hb, axis=2, keepdims=True) + 1e-12)
    X = np.cross(Ua[:, :, None, :], Ub[:, None, :, :]).reshape(len(Ac), 9, 3)
    nx = np.linalg.norm(X, axis=2, keepdims=True)
    X = np.where(nx > 1e-6, X / np.maximum(nx, 1e-12), Ua[:, :1, :])
    ax = np.concatenate([Ua, Ub, X], axis=1)
    ra = np.sum(np.abs(np.einsum("nkd,nad->nak", Ha, ax)), axis=2)
    rb = np.sum(np.abs(np.einsum("nkd,nad->nak", Hb, ax)), axis=2)
    dd = np.abs(np.einsum("nd,nad->na", Bc - Ac, ax))
    return np.maximum(0.0, np.min(ra + rb - dd, axis=1))


def penetration(P, spheres=(), capsules=(), margin=0.0):
    """sum of squared depths of points P (n,3) inside spheres [(centre, r)] and capsules [(a, b, r)].
    Cheap soft-collision term for IK costs ("the shield must not enter the torso")."""
    P = np.asarray(P, float)
    s = 0.0
    if len(spheres):
        C = np.array([c for c, r in spheres], float); R = np.array([r for c, r in spheres], float)
        d = np.linalg.norm(P[:, None, :] - C[None], axis=2)
        s += float(np.sum(np.square(np.maximum(0.0, R[None] + margin - d))))
    if len(capsules):
        A = np.array([c[0] for c in capsules], float); B = np.array([c[1] for c in capsules], float)
        Rc = np.array([c[2] for c in capsules], float)
        ab = B - A; ap = P[:, None, :] - A[None]
        tt = np.clip(np.einsum("nmk,mk->nm", ap, ab) / np.maximum(1e-9, np.einsum("mk,mk->m", ab, ab))[None], 0.0, 1.0)
        d = np.linalg.norm(ap - tt[..., None] * ab[None], axis=2)
        s += float(np.sum(np.square(np.maximum(0.0, Rc[None] + margin - d))))
    return s


def group_by_prefix(prefixes):
    """group_of function: a cube belongs to the first prefix its bone name starts with (else its bone name).
    E.g. ``group_by_prefix(["arm_l", "arm_r", "leg_l", "leg_r", "body"])``."""
    def g(c):
        n = c.bone.name
        for k in prefixes:
            if n.startswith(k): return k
        return n
    return g


def _related(a, b):
    """True if bone a is b, or one is the direct parent of the other (a joint)"""
    return a is b or a.parent is b or b.parent is a


class _Overlaps:
    """pre-filtered cube pairs for repeated pose_overlaps calls (same cubes, groups and ignores)"""
    def __init__(self, m, cubes=None, group_of=None, ignore=(), min_size=1.0, joints=True):
        from .core import _skip_bone
        group_of = group_of or (lambda c: c.bone.name)
        self.cs = [c for c in (cubes or m.cubes) if not _skip_bone(c.bone) and max(c.size()) >= min_size]
        gs = [group_of(c) for c in self.cs]
        ig = {frozenset(p) for p in ignore}
        n = len(self.cs)
        ok = np.ones((n, n), bool)
        gid = {}
        g = np.array([gid.setdefault(x, len(gid)) for x in gs])
        ok &= g[:, None] != g[None, :]
        for pair in ig:
            pr = list(pair)
            ia = np.array([x == pr[0] for x in gs]); ib = np.array([x == pr[-1] for x in gs])
            ok &= ~(ia[:, None] & ib[None, :]); ok &= ~(ib[:, None] & ia[None, :])
        if joints:
            bones = list({id(c.bone): c.bone for c in self.cs}.values())
            bi = {id(b): k for k, b in enumerate(bones)}
            rel = np.array([[_related(a, b) for b in bones] for a in bones])
            cb = np.array([bi[id(c.bone)] for c in self.cs])
            ok &= ~rel[cb[:, None], cb[None, :]]
        self.ok = np.triu(ok, 1)
        self.m = m
        self.local = []
        for c in self.cs:
            Mr = c.rot_matrix()
            ctr = np.array([(c.frm[i] + c.to[i]) / 2 for i in range(3)] + [1.0])
            h = np.array([(c.to[i] - c.frm[i]) / 2 for i in range(3)])
            self.local.append(((Mr @ ctr), Mr[:3, :3] * h))

    def run(self, pose=None, threshold=0.5):
        n = len(self.cs)
        if n < 2: return []
        mats = {}
        C = np.zeros((n, 3)); E = np.zeros((n, 3, 3))
        for k, c in enumerate(self.cs):
            M = mats.get(id(c.bone))
            if M is None: M = mats[id(c.bone)] = self.m._bone_mat(c.bone, pose)
            lc, le = self.local[k]
            C[k] = (M @ lc)[:3]; E[k] = M[:3, :3] @ le
        R = np.linalg.norm(E, axis=(1, 2))
        D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
        i, j = np.nonzero(self.ok & (D < R[:, None] + R[None, :]))
        if not len(i): return []
        d = obb_depths(C[i], E[i], C[j], E[j])
        keep = d > threshold
        return sorted(((float(dd), self.cs[a], self.cs[b]) for dd, a, b in zip(d[keep], i[keep], j[keep])), key=lambda x: -x[0])


def pose_overlaps(m, pose=None, cubes=None, group_of=None, ignore=(), min_size=1.0, threshold=0.5, joints=True):
    """cube pairs from different groups that sink more than ``threshold`` into each other in this pose.
    group_of(cube) -> key (default: bone name; a limb split into several bones can use :func:`group_by_prefix`).
    ``ignore`` = pairs of group keys that may touch (a hand gripping a weapon). ``joints=True`` also ignores
    cubes of a bone and its direct parent (they meet at the joint). Returns [(depth, cube_a, cube_b)],
    deepest first."""
    return _Overlaps(m, cubes, group_of, ignore, min_size, joints).run(pose, threshold)


def _label(c):
    """'bone' or 'bone/cube' (cube names are often repeated, bone names are unique)"""
    return c.bone.name if c.name == c.bone.name else "%s/%s" % (c.bone.name, c.name)


def check_anim_overlaps(m, anim_name=None, dt=0.1, group_of=None, ignore=(), min_size=1.0, threshold=0.5, joints=True):
    """run :func:`pose_overlaps` on every ``dt`` of each animation (or only ``anim_name``). Pairs that already
    overlap in the rest pose are built that way and are not reported.
    Returns [(anim, time, depth, "bone/cube", "bone/cube")], deepest first."""
    ov = _Overlaps(m, None, group_of, ignore, min_size, joints)
    rest = {frozenset((id(a), id(b))) for _, a, b in ov.run(None, threshold)}
    out = []
    for an in m.anims:
        if anim_name and an["name"] != anim_name: continue
        n = max(1, int(round(an["length"] / dt)))
        for i in range(n + 1):
            t = round(min(an["length"], i * dt), 4)
            for d, a, b in ov.run(m.sample(an["name"], t), threshold):
                if frozenset((id(a), id(b))) in rest: continue
                out.append((an["name"], t, round(d, 3), _label(a), _label(b)))
    return sorted(out, key=lambda x: -x[2])
