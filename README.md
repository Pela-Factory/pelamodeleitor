# pelamodeleitor

Build **Blockbench models (`.bbmodel`) for ModelEngine 4** from plain Python code: bones, cubes,
textures painted by code, keyframe animations and previews, without opening Blockbench.
It also ships the tools that make models behave in game: a **z-fighting detector and fixer**,
a **MEG4 sanity check**, **inverse kinematics** for feet planted on the floor, a **limb overlap check**
and a small **voxel toolkit** for structures.

The checks also work on **any existing `.bbmodel`**, hand-made in Blockbench or not, from the command line.

![walker example](docs/walker.png)

## Install

Python 3.9 or newer.

```bash
pip install git+https://github.com/Pela-Factory/pelamodeleitor.git
```

or, from a clone:

```bash
git clone https://github.com/Pela-Factory/pelamodeleitor.git
cd pelamodeleitor
pip install -e .
```

Dependencies: `numpy`, `pillow`, `scipy`. Optional: `ffmpeg` on your PATH for MP4 previews (GIFs need nothing extra).

## Check any .bbmodel (no coding needed)

```bash
pelamodeleitor-check my_mob.bbmodel
```

```
my_mob.bbmodel: 49 bones, 791 cubes, 30 animations

MEG4 rules
  cube 'arm_pad' rotation (('x', 10.0), ('z', 20.0)): MEG4 needs one axis, a multiple of 22.5 within +-45

Z-fighting (coplanar overlapping faces that flicker in game)
  o206.up  <->  o193.up   area 25.67, 0.027 apart
  ...
```

| Option | |
|---|---|
| `--fix fixed.bbmodel` | pushes z-fighting faces 0.06 apart and saves a copy; only the `from`/`to` of the moved cubes change, the rest of the file stays byte-for-byte the same data |
| `--overlaps` | plays every animation and reports parts of different bones that sink into each other (a shoulder pad entering the chest during an attack), with time and depth. Joints (parent/child bones) and contacts already present in the rest pose are ignored |
| `--anim NAME` | only that animation (repeatable) |
| `--preview DIR` | renders view and animation sheets with the model's own textures |
| `--threshold`, `--min-size`, `--dt`, `--gap`, `--max` | tuning, see `--help` |

Faces without texture or with a fully transparent texture area are not reported as z-fighting.
Meshes and locators are skipped; Molang keyframes are read as 0. From Python: `m = load_bbmodel(path)` gives a
`Model` that every tool below accepts, and `m.export(path)` saves it back.

## Minimal example

One bone, one cube, one procedural texture, one animation, exported to `.bbmodel`
([`examples/minimal.py`](examples/minimal.py)):

```python
from pelamodeleitor import Model, check_model, hexc, metal, wave, zfight

m = Model("spinning_block", ppu=4)                      # 4 texture pixels per model unit
core = m.bone("core", origin=(0, 8, 0))
m.box(core, center=(0, 8, 0), size=(8, 8, 8), mat=metal(hexc("B87333")), name="block")

m.anim("idle", 2.0, {core: {
    "rotation": [(0, (0, 0, 0)), (1, (0, 180, 0)), (2, (0, 360, 0))],
    "position": wave(2.0, (0, 1.5, 0)),                 # loopable sine bob
}})

assert check_model(m) == ([], [])                       # MEG4-safe bone names and rotations
assert not zfight(m)                                    # no flickering faces

m.export("spinning_block.bbmodel")
m.render(yaw=-30, pitch=15, scale=14, size=(320, 320), center=(0, 8, 0),
         pose=m.sample("idle", 0.5)).save("spinning_block.png")
```

Open the `.bbmodel` in Blockbench, or drop it into `plugins/ModelEngine/blueprints/` and run `/meg reload`.

A fuller example, [`examples/walker.py`](examples/walker.py), builds a small biped that walks in place with its
feet planted on the floor (per-frame leg IK), checks that no limb goes through the body, and writes preview
sheets and a GIF.

## What is in the box

### Models (`pelamodeleitor.core`, all exported at top level)

| | |
|---|---|
| `Model(name, ppu, seed)` | the model. `bone()`, `cube()`, `box()`, `anim()`, `export()`, `render()`, `sample()` |
| Shapes | `ybox` / `zbox` (any multiple of 22.5° folded into MEG4's ±45°), `prism` (8 or 16 sides), `xprism` / `zprism`, `cbox` / `rbox` (chamfered boxes), `lathe` (stacked prisms from a profile), `ring_y` / `ring_z`, `tube`, `limb` |
| World-space bones | `aim_bone`, `anchor`, `to_auth`, `limbw`, `limbr`: place bones and limbs between world points, whatever the parent rotation |
| Materials | `concrete`, `powder`, `wool`, `skin`, `metal`, `netherite`, `planks`, `stone`, `glow`, `spots`, `flat`, `with_detail`, `emissive` |
| World-space materials | `wmat`, `flat_w`, `holstein_w`, `solid_w`, `ramp_w`, `frost_w`, `ice_w`, `stone_w`, `glow_w`, `wmat_alpha` (cut-outs): patterns continue across faces and cubes |
| Animation helpers | `wave` (loopable sine keys), `blink`; `sample()` gives the pose at any time |

A material is just a function `fn(canvas)` that paints one face; write your own with `canvas.rect`, `canvas.px`,
`canvas.d` (a Pillow `ImageDraw`) or numpy. The texture atlas is packed automatically.

### Tools

| Tool | What it does |
|---|---|
| `load_bbmodel(path)` / `save_bbmodel(m, path)` | open any `.bbmodel` (box UV, per-face UV, inflate, free rotations, Blockbench 4 and 5) as a `Model`; save back only what changed |
| `pelamodeleitor-check` | command-line report of everything below for any file (see above) |
| `zfight(m)` | lists pairs of faces that are coplanar (within 0.035) and overlap, ignoring overlaps hidden inside other cubes. These flicker in game. |
| `fix_zfight(m)` | pushes the smaller face of each pair out by 0.06 until nothing is left; returns `(moved, remaining)` |
| `check_model(m)` | MEG4 sanity: duplicated bone names and cube rotations that are not single-axis multiples of 22.5° within ±45° |
| `Model.render(...)` | numpy z-buffer renderer: any yaw/pitch/scale, any pose, emissive bloom. No Blockbench needed |
| `preview.preview_sheets` | sheet of 5 views + sheet of animation frames, with a temporary floor |
| `preview.anim_frames`, `save_gif`, `save_mp4` | animated previews (MP4 needs ffmpeg) |
| `ik.two_bone_ik` | leg/arm IK that also keeps the foot flat (or tilted by a pitch); start from the previous frame so the knee never flips |
| `ik.Foot`, `ik.walk_cycle` | planted feet: a foot only moves during its steps, with an arc; walk cycles in place |
| `ik.bake` | sample a `pose_fn(t)` every frame and write it as an animation with simplified keyframes |
| `ik.solve_pose` | general numerical IK for any set of bone axes and point/direction targets, with an optional extra cost |
| `ik.check_anim_overlaps`, `ik.pose_overlaps` | oriented-box (SAT) test of every frame: which cubes of different body parts sink into each other, and how deep (pairs already touching at rest are ignored) |
| `ik.penetration`, `ik.obb_depths` | sphere/capsule and vectorized box penetration, cheap enough to use inside an IK cost |
| `vox.Vox` | block grid with palette: `fill`, `carve`, `cyl`, `cone`, `pyramid`, `arch_mask` (gothic arches), `Mix` (weighted random blocks) |
| `vox.iso` | isometric PNG preview of a structure |
| `vox.export_structure` | vanilla structure `.nbt` (structure blocks, `/place template`) |
| `blocks.check_palette`, `blocks.problem` | validates block ids and block-state properties against Minecraft 1.21.1 |

### Conventions

* Units are Blockbench pixels (16 per block). Front of the model is `-Z`.
* Rotations in animations follow Blockbench (`x` and `y` inverted relative to the rest rotation).
* Bones named `hitbox` or starting with `ob_` / `b_` (MEG4 hitbox tags) are skipped by previews and by `zfight`.
* `Model.hitbox(width, height, eye)` adds the MEG4 hitbox bone.

## Tests

```bash
pip install -e .[test]
pytest
```

## License

MIT, see [LICENSE](LICENSE).
