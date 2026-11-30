"""A small biped whose feet stay planted on the floor while it walks in place (per-frame leg IK).

Shows: bones with children, world-space materials, per-frame IK baked into an animation, the overlap check
(no limb going through the body), preview sheets and a GIF.

    python examples/walker.py [output_dir]
"""
import math
import os
import sys

from pelamodeleitor import Model, check_model, fix_zfight, frost_w, hexc, metal, stone_w, wool
from pelamodeleitor import ik, preview

out = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(out, exist_ok=True)

ANKLE_Y = 1.5                     # ankle pivot height when the foot rests on the floor
THIGH, SHIN = 6.0, 6.0
HIP_Y = ANKLE_Y + SHIN + THIGH    # legs straight in the rest pose

m = Model("walker", ppu=4, seed=7)
body_mat = stone_w("8E9AA6", "5E6873", seed=4)
limb_mat = frost_w("6B5A4A", frost="A89A86", amount=0.3)

hips = m.bone("hips", (0, HIP_Y, 0))
m.box(hips, (0, HIP_Y + 1, 0), (7, 3, 4), body_mat, "hips")
torso = m.bone("torso", (0, HIP_Y + 2, 0), hips)
m.box(torso, (0, HIP_Y + 6, 0), (8.5, 7, 4.6), body_mat, "torso")
head = m.bone("head", (0, HIP_Y + 9.5, 0), torso)
m.box(head, (0, HIP_Y + 12, 0), (5, 5, 5), wool(hexc("D9C8A0")), "head")
m.box(head, (0, HIP_Y + 12.4, -2.6), (3.4, 1, 0.4), metal(hexc("39D0FF"), rivets=False), "visor")

legs = {}
for side, x in (("l", 2.0), ("r", -2.0)):
    th = m.bone("thigh_" + side, (x, HIP_Y, 0), hips)
    m.box(th, (x, HIP_Y - THIGH / 2, 0), (2.4, THIGH + 0.4, 2.4), limb_mat, "thigh_" + side)
    sh = m.bone("shin_" + side, (x, HIP_Y - THIGH, 0), th)
    m.box(sh, (x, ANKLE_Y + SHIN / 2, 0), (2.0, SHIN, 2.0), limb_mat, "shin_" + side)
    ft = m.bone("foot_" + side, (x, ANKLE_Y, 0), sh)
    m.box(ft, (x, ANKLE_Y / 2, -0.8), (2.6, ANKLE_Y, 4.2), body_mat, "foot_" + side)
    legs[side] = (th, sh, ft, x)

# ------------------------------------------------------------------ walk cycle with planted feet
L = 1.2                            # loop length (s)
feet = {"l": ik.walk_cycle(L, v=7.0, swing=(0.0, 0.5), zc=0.0, x=2.0, ankle_y=ANKLE_Y, height=2.2),
        "r": ik.walk_cycle(L, v=7.0, swing=(0.6, 1.1), zc=0.0, x=-2.0, ankle_y=ANKLE_Y, height=2.2)}
prev = {"l": None, "r": None}      # last frame's leg solution -> no jumps between knee branches


def pose_at(t):
    bob = -0.9 - 0.35 * math.cos(4 * math.pi * t / L)          # hips lower a bit so the knees bend
    sway = 3.0 * math.sin(2 * math.pi * t / L)
    pose = {hips: {"position": (0, bob, 0), "rotation": (0, sway, 0)},
            torso: (2.0, -sway * 1.4, 0),
            head: (0, sway * 0.8, 0)}
    fk = ik.FK(pose)
    for side, (th, sh, ft, x) in legs.items():
        ax, ay, az, pitch = feet[side](t)
        sol, err = ik.two_bone_ik(th, sh, ft, (ax, ay, az), fk.M(hips), x0=prev[side], pitch=pitch)
        prev[side] = sol
        pose[th] = (sol[0], 0, sol[1])
        pose[sh] = (sol[2], 0, 0)
        pose[ft] = tuple(sol[3:6])
    return pose


ik.bake(m, "walk", L, pose_at, fps=20, tol=0.2)
m.anim("idle", 2.0, {torso: {"rotation": [(0, (0, 0, 0)), (1, (3, 0, 0)), (2, (0, 0, 0))]}})

# ------------------------------------------------------------------ checks
dup, bad = check_model(m)
assert not dup and not bad, (dup, bad)
moved, left = fix_zfight(m)
print("z-fighting: moved %d faces, %d left" % (moved, len(left)))

# feet really planted: while a foot is on the floor its ankle must stay at ANKLE_Y
worst = 0.0
for i in range(25):
    t = L * i / 24
    pose = ik.pose_by_bone(m, m.sample("walk", t))
    fk = ik.FK(pose)
    for side, (th, sh, ft, x) in legs.items():
        want = feet[side](t)
        if want[1] == ANKLE_Y:
            worst = max(worst, abs(fk.p(ft, ft.origin)[1] - ANKLE_Y))
print("worst planted-foot height error: %.3f units" % worst)

overlaps = ik.check_anim_overlaps(m, "walk", dt=0.1, threshold=0.3,
                                  group_of=ik.group_by_prefix(["hips", "torso", "head", "thigh_l", "shin_l", "foot_l",
                                                               "thigh_r", "shin_r", "foot_r"]),
                                  ignore=[("hips", "thigh_l"), ("hips", "thigh_r"), ("thigh_l", "shin_l"),
                                          ("thigh_r", "shin_r"), ("shin_l", "foot_l"), ("shin_r", "foot_r")])
print("limb overlaps:", overlaps[:5] or "none")

# ------------------------------------------------------------------ output
path = m.export(os.path.join(out, "walker.bbmodel"))
view = dict(scale=11, size=(300, 380), center=(0, 12, 0))
preview.preview_sheets(m, out, shots=[("walk", t) for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0)], **view)
preview.save_gif(preview.anim_frames(m, "walk", fps=20, yaw=-60, **view), os.path.join(out, "walker_walk.gif"))
print("wrote", path)
