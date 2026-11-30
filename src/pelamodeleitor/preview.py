"""Preview helpers: contact sheets of views and animation frames, a temporary floor, GIF / MP4 turntables.

Everything renders with ``Model.render`` (numpy z-buffer), so no Blockbench window is needed.
"""
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from .core import hexc, powder, with_detail

__all__ = ["font", "sheet", "add_floor", "remove_floor", "preview_sheets", "anim_frames", "save_gif", "save_mp4"]

DEFAULT_VIEWS = ((-28, 12), (28, 10), (90, 4), (150, 12), (0, 0))
DEFAULT_LABELS = ("3/4 left", "3/4 right", "side", "back", "front")


def font(sz=18):
    """a bold TrueType font if one is found, else Pillow's default"""
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(ims, labels, path=None, cols=None, bg=(28, 30, 34)):
    """paste images in a grid with a caption above each one; saves to ``path`` if given; returns the image"""
    cols = cols or len(ims)
    rows = (len(ims) + cols - 1) // cols
    w, h = ims[0].size
    S = Image.new("RGB", (w * cols, (h + 26) * rows), bg)
    d = ImageDraw.Draw(S)
    f = font(16)
    for i, (im, lb) in enumerate(zip(ims, labels)):
        x, y = (i % cols) * w, (i // cols) * (h + 26)
        S.paste(im, (x, y + 26))
        d.text((x + w // 2, y + 13), lb, font=f, fill=(230, 230, 235), anchor="mm")
    if path:
        S.save(path)
    return S


def add_floor(m, r=24, color="E8F2FA", grid="9FB4C8"):
    """add a tiled floor slab (top at y=0) under the model, only for previews; returns its bone"""
    g = hexc(grid)

    def tiles(cv):
        for k in range(0, cv.W, 64):
            cv.d.line([(k, 0), (k, cv.H - 1)], fill=g)
        for k in range(0, cv.H, 64):
            cv.d.line([(0, k), (cv.W - 1, k)], fill=g)
    fl = m.bone("preview_floor", (0, 0, 0))
    m.cube(fl, (-r, -r, -r), (r, 0, r), with_detail(powder(hexc(color), 1.0, 0), tiles, ("up",)), "preview_floor")
    return fl


def remove_floor(m, fl):
    """undo ``add_floor`` (call before ``export``)"""
    m.root.children.remove(fl)
    m.cubes = [c for c in m.cubes if c.bone is not fl]


def preview_sheets(m, out_dir, name=None, shots=(), views=DEFAULT_VIEWS, labels=DEFAULT_LABELS, cols=6,
                   floor=True, floor_r=24, pose=None, **render_kw):
    """Render a sheet of fixed views and, if ``shots`` = [(anim_name, time), ...], a sheet of animation frames.

    ``render_kw`` goes to ``Model.render`` (scale, size, center, ...). ``pose`` is used for the views sheet
    (e.g. ``m.sample("idle", 0.3)``). Returns (views_path, anims_path or None). The model is left unchanged.
    """
    name = name or m.name
    os.makedirs(out_dir, exist_ok=True)
    fl = add_floor(m, floor_r) if floor else None
    try:
        m._pack()
        p1 = os.path.join(out_dir, "%s_views.png" % name)
        sheet([m.render(yaw=y, pitch=p, pose=pose, **render_kw) for y, p in views], list(labels)[:len(views)], p1)
        p2 = None
        if shots:
            ims = [m.render(yaw=-28, pitch=12, pose=m.sample(a, t), **render_kw) for a, t in shots]
            p2 = os.path.join(out_dir, "%s_anims.png" % name)
            sheet(ims, ["%s %.2fs" % s for s in shots], p2, cols=cols)
    finally:
        if fl is not None:
            remove_floor(m, fl)
    return p1, p2


def anim_frames(m, anim_name, fps=20, yaw=-28, pitch=12, spin=0.0, **render_kw):
    """render every frame of an animation (``spin`` = degrees of camera turn per second); returns PIL images.
    Call ``m._pack()`` (or ``export``) first so the atlas exists."""
    a = [x for x in m.anims if x["name"] == anim_name][0]
    n = max(1, int(round(a["length"] * fps)))
    return [m.render(yaw=yaw + spin * i / fps, pitch=pitch, pose=m.sample(anim_name, i / fps), **render_kw) for i in range(n + 1)]


def save_gif(frames, path, fps=20):
    """save frames as a looping GIF (Pillow only)"""
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return path


def save_mp4(frames, path, fps=20, ffmpeg=None):
    """save frames as an H.264 MP4. Needs ffmpeg on PATH (or pass its path)."""
    exe = ffmpeg or shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found: install it or use save_gif()")
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(frames):
            im.save(os.path.join(tmp, "f%05d.png" % i))
        subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%05d.png"),
                        "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", path], check=True)
    return path
