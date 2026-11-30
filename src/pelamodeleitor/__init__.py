"""pelamodeleitor: build ModelEngine 4 compatible Blockbench models (.bbmodel) from Python code.

    from pelamodeleitor import *

gives you the model builder and materials (``Model``, ``hexc``, ``metal``, ``stone``...), the z-fighting tools
(``zfight``, ``fix_zfight``), ``check_model``, and the submodules ``ik``, ``preview``, ``vox`` and ``blocks``.
"""
from .core import *                      # noqa: F401,F403
from .core import (Model, Bone, Cube, Canvas, FACES, ZG, check_model, zfight, fix_zfight, flat, emissive,
                   wmat, flat_w, holstein_w, spot_field, yshade, noise3, texel_pos, face_normal, text_px,
                   wave, blink, euler_zyx, front_z, seg_dist)
from .wmaterials import *                # noqa: F401,F403
from .bbio import load_bbmodel, save_bbmodel   # noqa: F401
from . import ik, preview, vox, blocks, wmaterials, bbio   # noqa: F401

__version__ = "0.2.0"
