"""World-space materials with optional transparency.

These materials colour each texel from its position in model space (rest pose), so patterns such as
mottling, frost patches or colour ramps continue seamlessly across faces and across cubes.

Every material here is ``fn(canvas)``, like the ones in :mod:`pelamodeleitor.core`, and can be passed to
``Model.cube`` / ``Model.box`` directly.
"""
import numpy as np
from PIL import Image

from .core import _edges, hexc, noise3, texel_pos

__all__ = ["wmat_alpha", "rgb", "solid_w", "ramp_w", "frost_w", "ice_w", "glow_w", "stone_w"]


def wmat_alpha(fn, edge=0.88, grain=0.03):
    """Like ``core.wmat`` but ``fn(P, cv)`` may return ``(colors, keep_mask)``: texels where the mask is
    False become fully transparent (cut-outs, ragged edges)."""
    def mat(cv):
        P = texel_pos(cv)
        r = fn(P, cv)
        col, keep = r if isinstance(r, tuple) else (r, None)
        col = np.asarray(col, float)
        if col.ndim == 1:
            col = np.broadcast_to(col[:3], P.shape).copy()
        n = cv.nrng.uniform(-grain, grain, col.shape[:2])
        col = np.clip(col * (1 + n[:, :, None]), 0, 255).astype(np.uint8)
        a = np.full(col.shape[:2], 255, np.uint8) if keep is None else np.where(keep, 255, 0).astype(np.uint8)
        cv.img.paste(Image.fromarray(np.dstack([col, a]), "RGBA"), (0, 0))
        _edges(cv, edge, 0)
    return mat


def rgb(h):
    """hex string -> float RGB numpy array"""
    return np.array(hexc(h)[:3], float)


def solid_w(h, mottle=0.05, edge=0.86, grain=0.03, freq=1.1, seed=5, shade=None):
    """flat colour with soft world-space mottling; ``shade(P)`` can multiply it (e.g. ``core.yshade``)"""
    base = rgb(h)

    def fn(P, cv):
        col = np.broadcast_to(base, P.shape).copy() * (1 + mottle * noise3(P, seed, freq=freq))[..., None]
        if shade:
            col = col * shade(P)[..., None]
        return col
    return wmat_alpha(fn, edge, grain)


def ramp_w(h0, h1, y0, y1, mottle=0.05, edge=0.86, seed=5, freq=1.0, axis=1):
    """colour ramp: ``h0`` at coordinate ``y0`` -> ``h1`` at ``y1`` along ``axis`` (default vertical)"""
    a, b = rgb(h0), rgb(h1)

    def fn(P, cv):
        t = np.clip((P[..., axis] - y0) / (y1 - y0), 0, 1)[..., None]
        col = a + (b - a) * t
        return col * (1 + mottle * noise3(P, seed, freq=freq))[..., None]
    return wmat_alpha(fn, edge)


def frost_w(h, frost="EAF6FF", amount=0.35, mottle=0.06, edge=0.84, seed=9, freq=0.9, y_bias=None):
    """base colour with noisy patches of a second colour (frost, dust, moss...).
    ``y_bias(P)`` can add to the patch amount by position (e.g. more on top)."""
    base, fr = rgb(h), rgb(frost)

    def fn(P, cv):
        n = noise3(P, seed, freq=freq)
        t = np.clip((n - (1 - 2 * amount)) * 2.2, 0, 1)
        if y_bias is not None:
            t = np.clip(t + y_bias(P), 0, 1)
        col = base + (fr - base) * t[..., None]
        return col * (1 + mottle * noise3(P, seed + 1, freq=2.3))[..., None]
    return wmat_alpha(fn, edge)


def ice_w(h="8FC8FF", light="E4F6FF", dark="4C8DE6", seed=21, edge=0.9):
    """glossy ice/crystal: dark streaks and bright cracks"""
    base, li, dk = rgb(h), rgb(light), rgb(dark)

    def fn(P, cv):
        n = noise3(P * np.array([1, 2.2, 1]), seed, freq=0.9)
        col = base + (dk - base) * np.clip(-n, 0, 1)[..., None] * 0.8
        streak = np.abs(np.sin((P[..., 0] * 0.9 + P[..., 1] * 1.7 + P[..., 2] * 0.6) * 1.3 + 2 * n)) > 0.93
        return np.where(streak[..., None], li, col)
    return wmat_alpha(fn, edge, 0.02)


def glow_w(h, edge=1.0):
    """plain flat colour without grain (pair with ``core.emissive`` for lights)"""
    base = rgb(h)

    def fn(P, cv):
        return np.broadcast_to(base, P.shape).copy()
    return wmat_alpha(fn, edge, 0.0)


def stone_w(h="D9DCDD", dark="A9AEB4", seed=31, cracks=True, frost=None):
    """stone with darker veins, thin cracks and optional patches of a third colour"""
    base, dk = rgb(h), rgb(dark)
    fr = rgb(frost) if frost else None

    def fn(P, cv):
        n = noise3(P, seed, freq=0.7)
        col = base + (dk - base) * np.clip(n * 0.8, 0, 1)[..., None]
        if cracks:
            c = np.abs(noise3(P, seed + 3, freq=0.9)) < 0.025
            col = np.where(c[..., None], dk * 0.9, col)
        if fr is not None:
            t = np.clip(noise3(P, seed + 7, freq=0.8) * 1.6 - 0.4, 0, 1)
            col = col + (fr - col) * t[..., None]
        return col * (1 + 0.05 * noise3(P, seed + 1, freq=2.6))[..., None]
    return wmat_alpha(fn, 0.84)
