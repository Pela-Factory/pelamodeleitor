"""Minimal example: one bone, one cube, one painted texture, one animation -> spinning_block.bbmodel

    python examples/minimal.py [output_dir]
"""
import os
import sys

from pelamodeleitor import Model, check_model, hexc, metal, wave, zfight

out = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(out, exist_ok=True)

m = Model("spinning_block", ppu=4)                      # 4 texture pixels per model unit
core = m.bone("core", origin=(0, 8, 0))                 # pivot 8 units above the ground
m.box(core, center=(0, 8, 0), size=(8, 8, 8), mat=metal(hexc("B87333")), name="block")

# 2 second loop: a full turn around Y plus a gentle bob
m.anim("idle", 2.0, {core: {
    "rotation": [(0, (0, 0, 0)), (1, (0, 180, 0)), (2, (0, 360, 0))],
    "position": wave(2.0, (0, 1.5, 0)),
}})

dup, bad = check_model(m)                               # MEG4: unique bone names, legal cube rotations
assert not dup and not bad, (dup, bad)
assert not zfight(m)                                    # no coplanar overlapping faces

path = m.export(os.path.join(out, "spinning_block.bbmodel"))
m.render(yaw=-30, pitch=15, scale=14, size=(320, 320), center=(0, 8, 0),
         pose=m.sample("idle", 0.5)).save(os.path.join(out, "spinning_block.png"))
print("wrote", path)
