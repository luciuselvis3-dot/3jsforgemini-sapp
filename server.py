"""threejs-asset-forge v0.3.0: Full-stack PBR procedural & image-to-3D GLB MCP server.

Tools (10):
  1. build_procedural_glb       — Named primitives (incl. rounded_box, torus, tube, lathe,
                                  extrude), parent hierarchy, mirror/radial arrays, packed
                                  glTF 2.0 PBR textures (albedo + normal + metallicRoughness).
  2. generate_custom_mesh       — AST-sandboxed trimesh/numpy/scipy builder with PBR helpers.
  3. boolean_mesh_ops           — CSG booleans (difference, union, intersection) for cutouts,
                                  windows, holes, and compound hard-surface geometry.
  4. compose_scene              — Assemble multiple .glb assets into one grounded scene .glb.
  5. analyze_reference_image    — Extract palette, aspect ratio, symmetry, lathe profile &
                                  roughness hint from a reference image.
  6. reconstruct_mesh_from_image — Direct image-to-GLB (UV-mapped relief plaque or lathe).
  7. optimize_glb               — Weld vertices, clean degenerates, fix normals, optional
                                  decimation, and report before/after metrics.
  8. inspect_glb                — Triangle/vertex counts, bounds, materials, and node graph.
  9. render_turntable_preview   — Headless quad/triple PNG with floor grid, wireframe overlay,
                                  side-by-side reference image QA, and optional 360° turntable GIF.
 10. export_threejs_snippet     — Generate vanilla Three.js & React Three Fiber loader code with
                                  computed camera framing and node references.
 11. run_blender_script         — Optional headless Blender (bpy) bridge for photorealistic
                                  subdiv/bevels/baking when Blender is installed.

Resources:
  - forge://presets/materials
  - forge://presets/shapes

Prompts:
  - asset_from_description
  - asset_from_image

All exported GLB files use right-handed Y-up coordinates, centered on X/Z with
the model base resting at Y = 0 by default.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndimage
import trimesh
from PIL import Image
from trimesh.transformations import euler_matrix, rotation_matrix, translation_matrix
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

# Support both official MCP Python SDK v2 (MCPServer) and v1 (FastMCP).
try:
    from mcp.server import MCPServer as _ServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[no-redef]

# Headless matplotlib configuration (must occur before importing pyplot).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SERVER_NAME = "threejs-asset-forge"
mcp = _ServerClass(SERVER_NAME)

# ---------------------------------------------------------------------------
# Constants, Presets & Schema Catalog
# ---------------------------------------------------------------------------

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,127}$")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
_ALLOWED_SHAPES = frozenset(
    {
        "box",
        "rounded_box",
        "cylinder",
        "sphere",
        "capsule",
        "cone",
        "torus",
        "tube",
        "lathe",
        "extrude",
    }
)
_ALLOWED_TEXTURES = frozenset(
    {"none", "wood_grain", "brushed_metal", "concrete", "fabric", "brick", "noise_grain"}
)
_MAX_BUILDER_CODE_BYTES = 120_000
_MAX_PARTS = 1024

SHAPE_SCHEMAS: dict[str, dict[str, Any]] = {
    "box": {"dimensions": "[width, height, depth]", "notes": "Centered axis-aligned box."},
    "rounded_box": {"dimensions": "[width, height, depth] or [width, height, depth, bevel]", "notes": "Beveled hard-surface box."},
    "cylinder": {"dimensions": "[radius, height]", "notes": "Aligned vertically along +Y."},
    "sphere": {"dimensions": "[radius]", "notes": "Icosphere; set subdivisions (1-4)."},
    "capsule": {"dimensions": "[radius, height]", "notes": "Aligned vertically along +Y."},
    "cone": {"dimensions": "[radius, height]", "notes": "Base at bottom, apex along +Y."},
    "torus": {"dimensions": "[major_radius, minor_radius]", "notes": "Horizontal ring around +Y."},
    "tube": {"path": "[[x, y, z], ...]", "dimensions": "[radius]", "notes": "Swept pipe/cable/handle along 3D polyline."},
    "lathe": {"profile": "[[radius, y], ...]", "notes": "Revolved 360° around +Y."},
    "extrude": {"polygon": "[[x, z], ...]", "dimensions": "[height]", "notes": "2D polygon extruded vertically along +Y."},
}

MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "brushed_metal": {"color_hex": "#A8B2BD", "metallic": 0.92, "roughness": 0.28, "texture": "brushed_metal"},
    "chrome": {"color_hex": "#E2E8F0", "metallic": 1.0, "roughness": 0.08, "texture": "none"},
    "dark_steel": {"color_hex": "#333A42", "metallic": 0.88, "roughness": 0.36, "texture": "brushed_metal"},
    "gold": {"color_hex": "#E6B84C", "metallic": 0.98, "roughness": 0.20, "texture": "none"},
    "copper": {"color_hex": "#C8754A", "metallic": 0.95, "roughness": 0.26, "texture": "brushed_metal"},
    "matte_plastic": {"color_hex": "#CBD5E1", "metallic": 0.0, "roughness": 0.72, "texture": "noise_grain"},
    "glossy_plastic": {"color_hex": "#E2E8F0", "metallic": 0.0, "roughness": 0.16, "texture": "none"},
    "ceramic": {"color_hex": "#F1EFEA", "metallic": 0.0, "roughness": 0.14, "texture": "none"},
    "oak_wood": {"color_hex": "#B5835A", "metallic": 0.0, "roughness": 0.68, "texture": "wood_grain"},
    "walnut_wood": {"color_hex": "#5C3A21", "metallic": 0.0, "roughness": 0.62, "texture": "wood_grain"},
    "concrete": {"color_hex": "#8D9297", "metallic": 0.0, "roughness": 0.88, "texture": "concrete"},
    "brick": {"color_hex": "#9E4F3D", "metallic": 0.0, "roughness": 0.86, "texture": "brick"},
    "fabric": {"color_hex": "#64748B", "metallic": 0.0, "roughness": 0.92, "texture": "fabric"},
    "rubber": {"color_hex": "#1E2226", "metallic": 0.0, "roughness": 0.82, "texture": "noise_grain"},
    "glass": {"color_hex": "#DCEEF8", "metallic": 0.0, "roughness": 0.05, "opacity": 0.32, "texture": "none"},
    "emissive_cyan": {"color_hex": "#22D3EE", "metallic": 0.0, "roughness": 0.2, "emissive_hex": "#22D3EE", "emissive_intensity": 2.0},
    "emissive_warm": {"color_hex": "#FBBF24", "metallic": 0.0, "roughness": 0.25, "emissive_hex": "#F59E0B", "emissive_intensity": 2.0},
}

_ALLOWED_IMPORT_ROOTS = frozenset({"trimesh", "numpy", "scipy", "math", "PIL"})
_FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "help",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)
_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "RuntimeError",
    "ZeroDivisionError",
)


class ValidationError(ValueError):
    """Raised when tool input fails strict schema or safety validation."""


def _error_response(tool: str, exc: Exception) -> dict[str, Any]:
    return {"ok": False, "tool": tool, "error_type": type(exc).__name__, "error": str(exc)}


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _validate_asset_name(asset_name: str) -> str:
    if not isinstance(asset_name, str) or not _SAFE_NAME_RE.match(asset_name.strip()):
        raise ValidationError(
            "asset_name must start with an alphanumeric character and contain only "
            "letters, digits, underscores, or hyphens (1-128 chars)."
        )
    return asset_name.strip()


def _resolve_output_path(output_dir: str, asset_name: str, ext: str = ".glb") -> Path:
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValidationError("output_dir must be a non-empty directory path string.")
    base_dir = Path(output_dir).expanduser().resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{asset_name}{ext}"


def _resolve_existing_file(path_str: str, allowed_exts: set[str], label: str) -> Path:
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValidationError(f"{label} must be a non-empty file path.")
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise ValidationError(f"{label} not found: {path}")
    if path.suffix.lower() not in allowed_exts:
        raise ValidationError(f"{label} must have extension in {sorted(allowed_exts)}, got '{path.suffix}'.")
    return path


def _parse_vec3(value: Any, field_name: str, default: list[float] | None = None) -> list[float]:
    if value is None:
        if default is not None:
            return list(default)
        raise ValidationError(f"{field_name} is required and must be [x, y, z].")
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValidationError(f"{field_name} must be a list of exactly 3 finite numbers.")
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValidationError(f"{field_name} elements must be finite numbers.")
        out.append(float(item))
    return out


def _parse_hex_rgb(color_hex: Any, default: tuple[int, int, int] = (180, 188, 198)) -> tuple[int, int, int]:
    if color_hex is None:
        return default
    if not isinstance(color_hex, str) or not _HEX_COLOR_RE.match(color_hex.strip()):
        raise ValidationError(f"Hex color must be '#RRGGBB' or '#RGB', got {color_hex!r}.")
    raw = color_hex.strip()[1:]
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _clamp01(value: Any, name: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValidationError(f"{name} must be a finite number between 0 and 1.")
    return max(0.0, min(1.0, float(value)))


def _compose_transform(
    pos: list[float],
    rot_deg: list[float],
    scale: list[float] | None = None,
) -> np.ndarray:
    rot_rad = [math.radians(a) for a in rot_deg]
    tf = translation_matrix(pos) @ euler_matrix(rot_rad[0], rot_rad[1], rot_rad[2], axes="sxyz")
    if scale is not None:
        sm = np.eye(4, dtype=float)
        sm[0, 0], sm[1, 1], sm[2, 2] = scale[0], scale[1], scale[2]
        tf = tf @ sm
    return tf


# ---------------------------------------------------------------------------
# Packed glTF 2.0 Procedural PBR Textures & Materials
# ---------------------------------------------------------------------------


def _tileable_fbm(size: int, seed: int = 42, octaves: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for oct_i in range(octaves):
        sigma = max(1.0, (size / (2 ** (oct_i + 2))))
        base = rng.standard_normal((size, size)).astype(np.float32)
        layer = ndimage.gaussian_filter(base, sigma=sigma, mode="wrap")
        mn, mx = float(layer.min()), float(layer.max())
        if mx > mn:
            layer = (layer - mn) / (mx - mn)
        acc += layer * amp
        total_amp += amp
        amp *= 0.5
    return np.clip(acc / max(total_amp, 1e-6), 0.0, 1.0)


def _height_to_normal_map(height: np.ndarray, strength: float = 2.0) -> Image.Image:
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    dz = np.ones_like(height)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    rgb = np.stack([(-dx / norm) * 0.5 + 0.5, (-dy / norm) * 0.5 + 0.5, (dz / norm) * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def create_procedural_texture(
    kind: str,
    base_rgb: tuple[int, int, int] = (180, 188, 198),
    metallic_val: float = 0.0,
    roughness_val: float = 0.55,
    size: int = 256,
    seed: int = 42,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Generate seamless (albedo, normal, glTF metallicRoughness) PIL images.

    glTF 2.0 packs metallicRoughnessTexture as RGB where:
      - G channel = Roughness [0..255]
      - B channel = Metallic  [0..255]
    """
    kind = kind.lower()
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    fbm = _tileable_fbm(size, seed=seed, octaves=4)

    if kind == "wood_grain":
        rings = np.sin((x * 10.0 + fbm * 2.8) * 2.0 * math.pi) * 0.5 + 0.5
        fine = ndimage.gaussian_filter(
            np.random.default_rng(seed + 1).random((size, size)), sigma=(12.0, 0.7), mode="wrap"
        )
        h = np.clip(0.65 * rings + 0.35 * fine, 0.0, 1.0)
        shade = 0.70 + 0.38 * h
        rough = np.clip(roughness_val + 0.18 * (0.5 - h), 0.12, 0.98)
        normal_strength = 1.6
    elif kind == "brushed_metal":
        streaks = np.random.default_rng(seed).standard_normal((size, size)).astype(np.float32)
        streaks = ndimage.gaussian_filter(streaks, sigma=(0.6, 14.0), mode="wrap")
        mn, mx = float(streaks.min()), float(streaks.max())
        h = (streaks - mn) / max(mx - mn, 1e-6)
        shade = 0.86 + 0.22 * h
        rough = np.clip(roughness_val + 0.16 * (0.5 - h), 0.06, 0.92)
        normal_strength = 1.15
    elif kind == "concrete":
        speck = _tileable_fbm(size, seed=seed + 7, octaves=5)
        h = np.clip(0.6 * fbm + 0.4 * speck, 0.0, 1.0)
        shade = 0.76 + 0.34 * h
        rough = np.clip(roughness_val + 0.14 * (0.5 - h), 0.45, 1.0)
        normal_strength = 2.6
    elif kind == "fabric":
        warp = np.sin(x * 36.0 * 2.0 * math.pi) * 0.5 + 0.5
        weft = np.sin(y * 36.0 * 2.0 * math.pi) * 0.5 + 0.5
        weave = np.where((np.floor(x * 36.0) + np.floor(y * 36.0)) % 2 == 0, warp, weft)
        h = np.clip(0.8 * weave + 0.2 * fbm, 0.0, 1.0)
        shade = 0.78 + 0.30 * h
        rough = np.clip(roughness_val + 0.10 * (0.5 - h), 0.60, 1.0)
        normal_strength = 2.2
    elif kind == "brick":
        rows, cols = 8.0, 4.0
        ry = y * rows
        row_idx = np.floor(ry)
        rx = (x * cols + (row_idx % 2) * 0.5) % cols
        mortar = (((ry - row_idx) < 0.08) | ((rx - np.floor(rx)) < 0.05)).astype(np.float32)
        h = np.clip((1.0 - mortar) * (0.75 + 0.25 * fbm) + mortar * 0.15, 0.0, 1.0)
        shade = np.where(mortar > 0.5, 0.62, 0.80 + 0.30 * fbm)
        rough = np.clip(roughness_val + 0.15 * mortar + 0.08 * (0.5 - fbm), 0.45, 1.0)
        normal_strength = 3.5
    else:  # noise_grain
        h = fbm
        shade = 0.90 + 0.18 * h
        rough = np.clip(roughness_val + 0.14 * (0.5 - h), 0.12, 1.0)
        normal_strength = 1.2

    base = np.array(base_rgb, dtype=np.float32) / 255.0
    albedo_arr = np.clip(base[None, None, :] * shade[:, :, None], 0.0, 1.0)
    albedo_img = Image.fromarray((albedo_arr * 255.0).astype(np.uint8), mode="RGB")
    normal_img = _height_to_normal_map(h, strength=normal_strength)

    # Pack glTF 2.0 metallicRoughness texture: R=255, G=roughness, B=metallic.
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    mr[:, :, 2] = int(round(max(0.0, min(1.0, metallic_val)) * 255.0))
    mr_img = Image.fromarray(mr, mode="RGB")
    return albedo_img, normal_img, mr_img


def apply_box_uvs(mesh: trimesh.Trimesh, scale: float = 1.0) -> np.ndarray:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    normals = np.abs(np.asarray(mesh.vertex_normals, dtype=np.float64))
    uv = np.zeros((len(verts), 2), dtype=np.float64)
    nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
    x_dom = (nx >= ny) & (nx >= nz)
    y_dom = (ny > nx) & (ny >= nz)
    z_dom = ~(x_dom | y_dom)
    uv[x_dom, 0], uv[x_dom, 1] = verts[x_dom, 2] * scale, verts[x_dom, 1] * scale
    uv[y_dom, 0], uv[y_dom, 1] = verts[y_dom, 0] * scale, verts[y_dom, 2] * scale
    uv[z_dom, 0], uv[z_dom, 1] = verts[z_dom, 0] * scale, verts[z_dom, 1] * scale
    return uv


def make_pbr_material(
    color_hex: str | None = "#B4BCC6",
    metallic: float | None = None,
    roughness: float | None = None,
    emissive_hex: str | None = None,
    emissive_intensity: float = 1.0,
    opacity: float | None = None,
    texture: str | None = None,
    uv_scale: float = 1.5,
    preset: str | None = None,
    mesh: trimesh.Trimesh | None = None,
) -> PBRMaterial | TextureVisuals:
    cfg: dict[str, Any] = {}
    if preset:
        key = preset.lower().strip()
        if key not in MATERIAL_PRESETS:
            raise ValidationError(f"Unknown material preset {preset!r}. Choose from {sorted(MATERIAL_PRESETS)}.")
        cfg.update(MATERIAL_PRESETS[key])

    rgb = _parse_hex_rgb(color_hex if color_hex is not None else cfg.get("color_hex"), default=(180, 188, 198))
    met = _clamp01(metallic if metallic is not None else cfg.get("metallic"), "metallic", 0.0)
    rgh = _clamp01(roughness if roughness is not None else cfg.get("roughness"), "roughness", 0.55)
    opa = _clamp01(opacity if opacity is not None else cfg.get("opacity"), "opacity", 1.0)
    tex_kind = (texture if texture is not None else cfg.get("texture", "none")).lower().strip()
    if tex_kind not in _ALLOWED_TEXTURES:
        raise ValidationError(f"Unknown texture {tex_kind!r}. Choose from {sorted(_ALLOWED_TEXTURES)}.")

    em_hex = emissive_hex if emissive_hex is not None else cfg.get("emissive_hex")
    em_int = float(emissive_intensity if emissive_intensity is not None else cfg.get("emissive_intensity", 1.0))
    alpha_mode = "BLEND" if opa < 0.999 else "OPAQUE"

    kwargs: dict[str, Any] = {
        "baseColorFactor": [rgb[0], rgb[1], rgb[2], int(round(opa * 255))],
        "metallicFactor": met,
        "roughnessFactor": rgh,
        "alphaMode": alpha_mode,
        "doubleSided": alpha_mode == "BLEND",
    }
    if em_hex:
        er, eg, eb = _parse_hex_rgb(em_hex)
        kwargs["emissiveFactor"] = [
            min(1.0, (er / 255.0) * em_int),
            min(1.0, (eg / 255.0) * em_int),
            min(1.0, (eb / 255.0) * em_int),
        ]

    if tex_kind != "none":
        albedo_img, normal_img, mr_img = create_procedural_texture(
            tex_kind, base_rgb=rgb, metallic_val=met, roughness_val=rgh, size=256
        )
        kwargs["baseColorTexture"] = albedo_img
        kwargs["normalTexture"] = normal_img
        kwargs["metallicRoughnessTexture"] = mr_img
        kwargs["baseColorFactor"] = [255, 255, 255, int(round(opa * 255))]
        kwargs["metallicFactor"] = 1.0
        kwargs["roughnessFactor"] = 1.0

    mat = PBRMaterial(**kwargs)
    if mesh is not None:
        uv = apply_box_uvs(mesh, scale=uv_scale)
        mesh.visual = TextureVisuals(uv=uv, material=mat)
        return mesh.visual
    return mat


def _apply_part_material(mesh: trimesh.Trimesh, part: dict[str, Any]) -> None:
    mat_spec = part.get("material")
    if isinstance(mat_spec, str):
        mat_spec = {"preset": mat_spec}
    elif mat_spec is None:
        mat_spec = {}
    elif not isinstance(mat_spec, dict):
        raise ValidationError("part.material must be a dict or preset name string.")

    preset = mat_spec.get("preset")
    color_hex = mat_spec.get("color_hex", part.get("color_hex"))
    if preset and color_hex is None:
        color_hex = MATERIAL_PRESETS.get(preset.lower().strip(), {}).get("color_hex", "#B4BCC6")

    make_pbr_material(
        color_hex=color_hex,
        metallic=mat_spec.get("metallic"),
        roughness=mat_spec.get("roughness"),
        emissive_hex=mat_spec.get("emissive_hex"),
        emissive_intensity=mat_spec.get("emissive_intensity", 1.0),
        opacity=mat_spec.get("opacity"),
        texture=mat_spec.get("texture"),
        uv_scale=float(mat_spec.get("uv_scale", 1.5)),
        preset=preset,
        mesh=mesh,
    )


# ---------------------------------------------------------------------------
# High-Detail Y-Up Primitive Builders (incl. tube/pipe)
# ---------------------------------------------------------------------------


def _build_rounded_box(width: float, height: float, depth: float, bevel: float, segments: int = 2) -> trimesh.Trimesh:
    r = min(bevel, width * 0.45, height * 0.45, depth * 0.45)
    if r <= 1e-5:
        return trimesh.creation.box(extents=[width, height, depth])
    hx, hy, hz = max(width - 2 * r, 1e-4) * 0.5, max(height - 2 * r, 1e-4) * 0.5, max(depth - 2 * r, 1e-4) * 0.5
    sphere = trimesh.creation.icosphere(subdivisions=max(1, min(3, segments)), radius=r)
    sv = np.asarray(sphere.vertices, dtype=float)
    pts = [sv + np.array([sx, sy, sz]) for sx in (-hx, hx) for sy in (-hy, hy) for sz in (-hz, hz)]
    hull = trimesh.convex.convex_hull(np.vstack(pts))
    hull.fix_normals()
    return hull


def _build_tube(path_pts: list[Any], radius: float, sections: int = 16) -> trimesh.Trimesh:
    """Sweep a circular cross-section along a 3D polyline (cables, pipes, handles, rails)."""
    if not isinstance(path_pts, (list, tuple)) or len(path_pts) < 2:
        raise ValidationError("tube shape requires 'path' with at least 2 [x, y, z] points.")
    pts = np.asarray([[float(c) for c in p] for p in path_pts], dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise ValidationError("Each point in tube 'path' must be 3 finite numbers [x, y, z].")

    segments: list[trimesh.Trimesh] = []
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            continue
        seg = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
        direction = vec / length
        rot = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction)
        seg.apply_transform(rot)
        seg.apply_translation(0.5 * (p0 + p1))
        segments.append(seg)
        # Joint sphere for smooth corners.
        if 0 < i < len(pts) - 1:
            joint = trimesh.creation.icosphere(subdivisions=2, radius=radius * 0.999)
            joint.apply_translation(p0)
            segments.append(joint)

    if not segments:
        raise ValidationError("tube path has zero total length.")
    mesh = trimesh.util.concatenate(segments)
    mesh.fix_normals()
    return mesh


def _build_lathe(profile: list[Any], sections: int = 48) -> trimesh.Trimesh:
    if not isinstance(profile, (list, tuple)) or len(profile) < 2:
        raise ValidationError("lathe shape requires a 'profile' list of at least 2 [radius, y] points.")
    pts = []
    for p in profile:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValidationError("Each lathe profile point must be [radius, y].")
        r, y = float(p[0]), float(p[1])
        if not (math.isfinite(r) and math.isfinite(y)) or r < 0.0:
            raise ValidationError(f"Invalid lathe point {p}; radius must be >= 0 and finite.")
        pts.append([max(r, 1e-4), y])
    mesh = trimesh.creation.revolve(np.asarray(pts, dtype=float), sections=max(8, min(128, int(sections))))
    mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
    mesh.apply_translation([0.0, -float(mesh.bounds[:, 1].mean()), 0.0])
    mesh.fix_normals()
    return mesh


def _build_extrude(polygon_2d: list[Any], height: float) -> trimesh.Trimesh:
    from shapely.geometry import Polygon

    if not isinstance(polygon_2d, (list, tuple)) or len(polygon_2d) < 3:
        raise ValidationError("extrude requires 'polygon' with at least 3 [x, z] points.")
    poly = Polygon([(float(p[0]), float(p[1])) for p in polygon_2d])
    if not poly.is_valid:
        poly = poly.buffer(0)
    mesh = trimesh.creation.extrude_polygon(poly, height=float(height))
    mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
    mesh.apply_translation([0.0, -float(mesh.bounds[:, 1].mean()), 0.0])
    mesh.fix_normals()
    return mesh


def _create_primitive_from_part(part: dict[str, Any], shape: str) -> trimesh.Trimesh:
    if shape == "lathe":
        return _build_lathe(part.get("profile", []), sections=int(part.get("sections", 48)))
    if shape == "extrude":
        dims = part.get("dimensions")
        height = float(dims[0]) if isinstance(dims, (list, tuple)) and len(dims) >= 1 else float(part.get("height", 0.2))
        if height <= 0:
            raise ValidationError("extrude height must be positive.")
        return _build_extrude(part.get("polygon", []), height=height)
    if shape == "tube":
        dims = part.get("dimensions")
        radius = float(dims[0]) if isinstance(dims, (list, tuple)) and len(dims) >= 1 else float(part.get("radius", 0.05))
        if radius <= 0:
            raise ValidationError("tube radius must be positive.")
        return _build_tube(part.get("path", []), radius=radius, sections=max(8, min(48, int(part.get("sections", 16)))))

    dimensions = part.get("dimensions")
    if not isinstance(dimensions, (list, tuple)) or not dimensions:
        raise ValidationError(f"dimensions for '{shape}' must be a non-empty list of positive numbers.")
    vals = [float(v) for v in dimensions]
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise ValidationError(f"dimensions for '{shape}' must be finite positive numbers.")
    sections = max(8, min(128, int(part.get("sections", 40))))

    if shape == "box":
        if len(vals) != 3:
            raise ValidationError("box requires [width, height, depth].")
        mesh = trimesh.creation.box(extents=vals)
    elif shape == "rounded_box":
        if len(vals) not in (3, 4):
            raise ValidationError("rounded_box requires [width, height, depth] or [width, height, depth, bevel].")
        bevel = vals[3] if len(vals) == 4 else min(vals[0], vals[1], vals[2]) * 0.12
        mesh = _build_rounded_box(vals[0], vals[1], vals[2], bevel=bevel, segments=int(part.get("subdivisions", 2)))
    elif shape == "sphere":
        if len(vals) != 1:
            raise ValidationError("sphere requires [radius].")
        mesh = trimesh.creation.icosphere(subdivisions=max(1, min(4, int(part.get("subdivisions", 3)))), radius=vals[0])
    elif shape == "cylinder":
        if len(vals) != 2:
            raise ValidationError("cylinder requires [radius, height].")
        mesh = trimesh.creation.cylinder(radius=vals[0], height=vals[1], sections=sections)
        mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
    elif shape == "capsule":
        if len(vals) != 2:
            raise ValidationError("capsule requires [radius, height].")
        mesh = trimesh.creation.capsule(radius=vals[0], height=vals[1], count=[24, 24])
        mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
        mesh.apply_translation([0.0, -float(mesh.bounds[:, 1].mean()), 0.0])
    elif shape == "cone":
        if len(vals) != 2:
            raise ValidationError("cone requires [radius, height].")
        mesh = trimesh.creation.cone(radius=vals[0], height=vals[1], sections=sections)
        mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
        mesh.apply_translation([0.0, -float(mesh.bounds[:, 1].mean()), 0.0])
    elif shape == "torus":
        if len(vals) != 2:
            raise ValidationError("torus requires [major_radius, minor_radius].")
        mesh = trimesh.creation.torus(major_radius=vals[0], minor_radius=vals[1], major_sections=sections, minor_sections=24)
        mesh.apply_transform(rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]))
    else:
        raise ValidationError(f"Unsupported shape: {shape!r}.")

    for _ in range(min(2, max(0, int(part.get("subdivide", 0))))):
        mesh = mesh.subdivide()
    return mesh


# ---------------------------------------------------------------------------
# Scene Normalization, Stats & Security Sandbox
# ---------------------------------------------------------------------------


def _scene_bounds(scene: trimesh.Scene) -> tuple[np.ndarray, np.ndarray]:
    if scene.is_empty:
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float)
    b = np.asarray(scene.bounds, dtype=float)
    if b.shape != (2, 3) or not np.all(np.isfinite(b)):
        raise ValidationError("Scene has invalid or non-finite bounds.")
    return b[0], b[1]


def _normalize_scene(scene: trimesh.Scene, center_xz: bool = True, ground_at_zero: bool = True) -> np.ndarray:
    if scene.is_empty or (not center_xz and not ground_at_zero):
        return np.zeros(3, dtype=float)
    bmin, bmax = _scene_bounds(scene)
    shift = np.zeros(3, dtype=float)
    if center_xz:
        shift[0] = -0.5 * (bmin[0] + bmax[0])
        shift[2] = -0.5 * (bmin[2] + bmax[2])
    if ground_at_zero:
        shift[1] = -bmin[1]

    if not np.allclose(shift, 0.0):
        t = translation_matrix(shift)
        base_frame = scene.graph.base_frame
        children = [dst for src, dst in scene.graph.transforms.edge_data.keys() if src == base_frame]
        for child in children:
            current_tf, geom_name = scene.graph.get(frame_to=child, frame_from=base_frame)
            scene.graph.update(frame_from=base_frame, frame_to=child, matrix=t @ current_tf, geometry=geom_name)
    return shift


def _collect_scene_stats(scene: trimesh.Scene) -> dict[str, Any]:
    total_triangles = 0
    total_vertices = 0
    nodes_info: list[dict[str, Any]] = []

    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph.get(frame_to=node_name)
        geom = scene.geometry.get(geom_name)
        if geom is None or not hasattr(geom, "faces"):
            continue
        tri_count = int(len(geom.faces))
        vert_count = int(len(geom.vertices))
        total_triangles += tri_count
        total_vertices += vert_count

        local_b = np.asarray(geom.bounds, dtype=float)
        hom = np.column_stack([geom.vertices, np.ones(len(geom.vertices))])
        world_verts = (transform @ hom.T).T[:, :3]
        world_min, world_max = world_verts.min(axis=0), world_verts.max(axis=0)

        mat_info = None
        if hasattr(geom.visual, "material") and geom.visual.material is not None:
            mat = geom.visual.material
            mat_info = {
                "type": type(mat).__name__,
                "has_base_color_texture": getattr(mat, "baseColorTexture", None) is not None,
                "has_normal_texture": getattr(mat, "normalTexture", None) is not None,
                "has_metallic_roughness_texture": getattr(mat, "metallicRoughnessTexture", None) is not None,
                "metallic": getattr(mat, "metallicFactor", None),
                "roughness": getattr(mat, "roughnessFactor", None),
            }

        nodes_info.append(
            {
                "node_name": str(node_name),
                "geometry_name": str(geom_name),
                "triangle_count": tri_count,
                "vertex_count": vert_count,
                "material": mat_info,
                "local_bounds": {
                    "min": [round(float(v), 6) for v in local_b[0]],
                    "max": [round(float(v), 6) for v in local_b[1]],
                    "extents": [round(float(v), 6) for v in (local_b[1] - local_b[0])],
                },
                "world_bounds": {
                    "min": [round(float(v), 6) for v in world_min],
                    "max": [round(float(v), 6) for v in world_max],
                    "extents": [round(float(v), 6) for v in (world_max - world_min)],
                },
            }
        )

    bmin, bmax = _scene_bounds(scene)
    extents = bmax - bmin
    center = 0.5 * (bmin + bmax)
    return {
        "total_triangles": total_triangles,
        "total_vertices": total_vertices,
        "bounds_min": [round(float(v), 6) for v in bmin],
        "bounds_max": [round(float(v), 6) for v in bmax],
        "bounding_box_size": [round(float(v), 6) for v in extents],
        "center_offset": [round(float(v), 6) for v in center],
        "nodes": nodes_info,
    }


def _export_and_summarize(
    scene: trimesh.Scene, output_dir: str, asset_name: str, center_xz: bool, ground_at_zero: bool
) -> dict[str, Any]:
    _normalize_scene(scene, center_xz=center_xz, ground_at_zero=ground_at_zero)
    out_path = _resolve_output_path(output_dir, asset_name, ext=".glb")
    glb_bytes = scene.export(file_type="glb")
    out_path.write_bytes(glb_bytes)
    stats = _collect_scene_stats(scene)
    return {
        "ok": True,
        "glb_path": str(out_path),
        "file_size_bytes": len(glb_bytes),
        "coordinate_system": "Y-up right-handed",
        "extents": stats["bounding_box_size"],
        "bounds_min": stats["bounds_min"],
        "bounds_max": stats["bounds_max"],
        "center_offset": stats["center_offset"],
        "total_triangles": stats["total_triangles"],
        "total_vertices": stats["total_vertices"],
        "nodes": [n["node_name"] for n in stats["nodes"]],
    }


def _validate_builder_ast(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise ValidationError("builder_code must be a non-empty Python snippet.")
    if len(code.encode("utf-8")) > _MAX_BUILDER_CODE_BYTES:
        raise ValidationError(f"builder_code exceeds maximum size of {_MAX_BUILDER_CODE_BYTES} bytes.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValidationError(f"Syntax error in builder_code at line {exc.lineno}: {exc.msg}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_IMPORT_ROOTS:
                    raise ValidationError(f"Disallowed import '{alias.name}'. Only {sorted(_ALLOWED_IMPORT_ROOTS)} allowed.")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in _ALLOWED_IMPORT_ROOTS:
                raise ValidationError(f"Disallowed import from '{node.module}'. Only {sorted(_ALLOWED_IMPORT_ROOTS)} allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            raise ValidationError(f"Access to dunder attribute '{node.attr}' is disallowed.")
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id.endswith("__"):
            raise ValidationError(f"Use of dunder name '{node.id}' is disallowed.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALL_NAMES:
            raise ValidationError(f"Call to '{node.func.id}()' is disallowed in builder_code.")
    return tree


def _safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0 or name.split(".")[0] not in _ALLOWED_IMPORT_ROOTS:
        raise ValidationError(f"Import of '{name}' is blocked by the sandbox.")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _make_restricted_builtins() -> dict[str, Any]:
    safe = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe["__import__"] = _safe_import
    return safe


# ---------------------------------------------------------------------------
# Headless Preview Renderer (PNG Contact Sheet + Floor Grid + 360° GIF)
# ---------------------------------------------------------------------------


def _sample_face_rgba(geom: trimesh.Trimesh) -> np.ndarray:
    n_faces = len(geom.faces)
    default = np.tile(np.array([0.62, 0.69, 0.78, 1.0], dtype=float), (n_faces, 1))
    vis = geom.visual
    try:
        if hasattr(vis, "face_colors") and vis.face_colors is not None and len(vis.face_colors) == n_faces:
            fc = np.asarray(vis.face_colors, dtype=float) / 255.0
            return np.clip(np.column_stack([fc, np.ones(n_faces)]) if fc.shape[1] == 3 else fc, 0.0, 1.0)
        mat = getattr(vis, "material", None)
        if mat is not None:
            tex = getattr(mat, "baseColorTexture", None)
            uv = getattr(vis, "uv", None)
            if tex is not None and uv is not None and len(uv) == len(geom.vertices):
                arr = np.asarray(tex.convert("RGBA"), dtype=float) / 255.0
                h, w = arr.shape[:2]
                face_uv = uv[geom.faces].mean(axis=1)
                px = np.clip((np.mod(face_uv[:, 0], 1.0) * (w - 1)).astype(int), 0, w - 1)
                py = np.clip((np.mod(1.0 - face_uv[:, 1], 1.0) * (h - 1)).astype(int), 0, h - 1)
                return arr[py, px]
            bcf = getattr(mat, "baseColorFactor", None)
            if bcf is not None and len(bcf) >= 3:
                col = np.asarray(bcf[:4] if len(bcf) >= 4 else [*bcf[:3], 255], dtype=float)
                if col.max() > 1.0:
                    col = col / 255.0
                return np.tile(np.clip(col, 0.0, 1.0), (n_faces, 1))
    except Exception:
        pass
    return default


def _collect_shaded_triangles(scene: trimesh.Scene, max_faces: int = 35_000) -> tuple[np.ndarray, np.ndarray]:
    all_tris: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    key_light = np.array([0.45, 0.78, 0.43], dtype=float)
    key_light /= np.linalg.norm(key_light)
    rim_light = np.array([-0.6, 0.35, -0.7], dtype=float)
    rim_light /= np.linalg.norm(rim_light)

    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph.get(frame_to=node_name)
        geom = scene.geometry.get(geom_name)
        if geom is None or not hasattr(geom, "faces") or len(geom.faces) == 0:
            continue
        verts = np.asarray(geom.vertices, dtype=float)
        hom = np.column_stack([verts, np.ones(len(verts))])
        world_verts = (transform @ hom.T).T[:, :3]
        tris = world_verts[geom.faces]
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(norms == 0, 1.0, norms)
        intensity = 0.32 + 0.56 * np.clip(normals @ key_light, 0.0, 1.0) + 0.16 * np.clip(normals @ rim_light, 0.0, 1.0)
        base_rgba = _sample_face_rgba(geom)
        shaded = np.empty_like(base_rgba)
        shaded[:, :3] = np.clip(base_rgba[:, :3] * intensity[:, None], 0.0, 1.0)
        shaded[:, 3] = base_rgba[:, 3]
        # Map Y-up (X, Y, Z) -> Matplotlib Z-up display (X, Z, Y).
        all_tris.append(tris[:, :, [0, 2, 1]])
        all_colors.append(shaded)

    if not all_tris:
        raise ValidationError("GLB scene contains no renderable triangle geometry.")
    tris_cat = np.concatenate(all_tris, axis=0)
    colors_cat = np.concatenate(all_colors, axis=0)
    if len(tris_cat) > max_faces:
        step = int(math.ceil(len(tris_cat) / max_faces))
        tris_cat = tris_cat[::step]
        colors_cat = colors_cat[::step]
    return tris_cat, colors_cat


def _draw_floor_grid(ax: Any, cx: float, cz: float, span: float) -> None:
    """Draw a subtle Y=0 reference grid plane in display coordinates (X, Z, Y)."""
    xs = np.linspace(cx - span, cx + span, 5)
    zs = np.linspace(cz - span, cz + span, 5)
    for xv in xs:
        ax.plot([xv, xv], [cz - span, cz + span], [0.0, 0.0], color="#CBD5E1", linewidth=0.5, alpha=0.65)
    for zv in zs:
        ax.plot([cx - span, cx + span], [zv, zv], [0.0, 0.0], color="#CBD5E1", linewidth=0.5, alpha=0.65)


def _render_preview_png(
    scene: trimesh.Scene,
    out_path: Path,
    mode: str = "quad",
    wireframe: bool = False,
    reference_image_path: str = "",
) -> None:
    tris_cat, colors_cat = _collect_shaded_triangles(scene)
    bmin, bmax = _scene_bounds(scene)
    extents = bmax - bmin
    disp_min = np.array([bmin[0], bmin[2], bmin[1]])
    disp_max = np.array([bmax[0], bmax[2], bmax[1]])
    center = 0.5 * (disp_min + disp_max)
    half_span = max(float(np.max(disp_max - disp_min)) * 0.62, 0.05)

    views = (
        [("Front (+Z)", 0, -90), ("Side (+X)", 0, 0), ("Isometric", 24, -48)]
        if mode == "triple"
        else [("Front (+Z)", 0, -90), ("Right (+X)", 0, 0), ("Back (-Z)", 0, 90), ("Isometric", 24, -48)]
    )
    ref_img = np.asarray(Image.open(reference_image_path).convert("RGB")) if reference_image_path and Path(reference_image_path).is_file() else None
    n_cols = len(views) + (1 if ref_img is not None else 0)
    fig = plt.figure(figsize=(4.4 * n_cols, 4.8), dpi=140, facecolor="#F5F7FA")
    fig.suptitle(
        f"{out_path.stem}  |  W×H×D: {extents[0]:.3f} × {extents[1]:.3f} × {extents[2]:.3f}  |  {len(tris_cat):,} tris  |  Y-up",
        fontsize=11,
        fontweight="bold",
        color="#1E293B",
        y=0.97,
    )

    col_idx = 1
    if ref_img is not None:
        ax_ref = fig.add_subplot(1, n_cols, col_idx, facecolor="#FFFFFF")
        ax_ref.imshow(ref_img)
        ax_ref.set_title("Reference Image", fontsize=10, fontweight="bold", color="#0F172A", pad=6)
        ax_ref.axis("off")
        col_idx += 1

    edge_color = "#1E293B" if wireframe else "none"
    lw = 0.25 if wireframe else 0.0
    for label, elev, azim in views:
        ax = fig.add_subplot(1, n_cols, col_idx, projection="3d", facecolor="#FFFFFF")
        _draw_floor_grid(ax, center[0], center[1], half_span * 0.92)
        poly = Poly3DCollection(tris_cat, facecolors=colors_cat, edgecolors=edge_color, linewidths=lw, shade=False)
        ax.add_collection3d(poly)
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_zlim(min(0.0, center[2] - half_span), max(center[2] + half_span, half_span * 0.2))
        try:
            ax.set_box_aspect((1.0, 1.0, 1.0))
        except Exception:
            pass
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(label, fontsize=10, fontweight="bold", color="#334155", pad=6)
        ax.set_xlabel("X", fontsize=7, color="#64748B", labelpad=1)
        ax.set_ylabel("Z", fontsize=7, color="#64748B", labelpad=1)
        ax.set_zlabel("Y (up)", fontsize=7, color="#64748B", labelpad=1)
        ax.tick_params(labelsize=6, colors="#94A3B8")
        ax.grid(True, color="#E2E8F0", linewidth=0.5)
        col_idx += 1

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _render_turntable_gif(scene: trimesh.Scene, gif_path: Path, frames: int = 24, elev: float = 22.0) -> None:
    tris_cat, colors_cat = _collect_shaded_triangles(scene, max_faces=18_000)
    bmin, bmax = _scene_bounds(scene)
    disp_min = np.array([bmin[0], bmin[2], bmin[1]])
    disp_max = np.array([bmax[0], bmax[2], bmax[1]])
    center = 0.5 * (disp_min + disp_max)
    half_span = max(float(np.max(disp_max - disp_min)) * 0.62, 0.05)

    pil_frames: list[Image.Image] = []
    fig = plt.figure(figsize=(4.2, 4.2), dpi=100, facecolor="#F8FAFC")
    ax = fig.add_subplot(1, 1, 1, projection="3d", facecolor="#FFFFFF")
    _draw_floor_grid(ax, center[0], center[1], half_span * 0.92)
    poly = Poly3DCollection(tris_cat, facecolors=colors_cat, edgecolors="none", linewidths=0.0, shade=False)
    ax.add_collection3d(poly)
    ax.set_xlim(center[0] - half_span, center[0] + half_span)
    ax.set_ylim(center[1] - half_span, center[1] + half_span)
    ax.set_zlim(min(0.0, center[2] - half_span), max(center[2] + half_span, half_span * 0.2))
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass
    ax.axis("off")

    for i in range(max(8, min(60, frames))):
        azim = -90.0 + (360.0 * i) / frames
        ax.view_init(elev=elev, azim=azim)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="#F8FAFC", bbox_inches="tight", pad_inches=0.05)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("RGB"))
    plt.close(fig)

    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=90,
        loop=0,
        optimize=True,
    )


# ---------------------------------------------------------------------------
# Image Analysis Helpers
# ---------------------------------------------------------------------------


def _foreground_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(float)
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(rgb.astype(float) - bg_color[None, None, :], axis=-1)
    mask = dist > max(22.0, float(np.percentile(dist, 55)) * 0.65)
    mask = ndimage.binary_opening(ndimage.binary_fill_holes(mask), iterations=1)
    return mask if mask.sum() >= (h * w * 0.02) else np.ones((h, w), dtype=bool)


def _extract_palette(rgb: np.ndarray, mask: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    pixels = rgb[mask]
    if len(pixels) == 0:
        return []
    quant = (pixels // 32) * 32 + 16
    vals, counts = np.unique(quant.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(-counts)[:k]
    total = float(counts.sum())
    return [
        {"hex": f"#{int(vals[i][0]):02X}{int(vals[i][1]):02X}{int(vals[i][2]):02X}", "coverage_pct": round(100.0 * float(counts[i]) / total, 1)}
        for i in order
    ]


# ---------------------------------------------------------------------------
# MCP Resources & Prompts
# ---------------------------------------------------------------------------


@mcp.resource("forge://presets/materials")
def resource_materials() -> str:
    """JSON catalog of built-in glTF 2.0 PBR material presets and texture generators."""
    return json.dumps(
        {"presets": MATERIAL_PRESETS, "textures": sorted(_ALLOWED_TEXTURES)},
        indent=2,
    )


@mcp.resource("forge://presets/shapes")
def resource_shapes() -> str:
    """JSON catalog of supported procedural Y-up primitive schemas."""
    return json.dumps(SHAPE_SCHEMAS, indent=2)


@mcp.prompt("asset_from_description")
def prompt_asset_from_description(description: str) -> str:
    """Structured workflow prompt for building a high-detail PBR GLB from text."""
    return (
        f"Create a highly detailed, properly proportioned Three.js GLB asset for: {description}\n\n"
        "Workflow:\n"
        "1. Decompose the object into named mechanical/structural parts (use rounded_box, lathe, tube, extrude, "
        "torus, mirror_x/z, radial_repeat, and parent nodes for clean hierarchy).\n"
        "2. Assign realistic PBR material presets or custom metallic/roughness + procedural texture maps.\n"
        "3. Build with `build_procedural_glb` (or `boolean_mesh_ops` / `generate_custom_mesh` for cutouts/custom math).\n"
        "4. Call `render_turntable_preview` (quad mode) to inspect proportions, floating parts, and floor contact at Y=0.\n"
        "5. Refine dimensions or materials if anything looks off, then call `optimize_glb` and `export_threejs_snippet`."
    )


@mcp.prompt("asset_from_image")
def prompt_asset_from_image(image_path: str) -> str:
    """Structured workflow prompt for accurately reconstructing a 3D GLB from a reference image."""
    return (
        f"Reconstruct an accurate, high-detail Three.js GLB asset from the reference image: {image_path}\n\n"
        "Workflow:\n"
        "1. Call `analyze_reference_image` to extract dominant_palette, aspect ratio, bilateral_symmetry_score, "
        "suggested_roughness, and lathe_profile_ry.\n"
        "2. If highly symmetric, build with `build_procedural_glb(shape='lathe')` or `reconstruct_mesh_from_image(mode='lathe')`. "
        "Otherwise compose named parts matching the aspect ratio and palette, or use `reconstruct_mesh_from_image(mode='relief')`.\n"
        "3. Call `render_turntable_preview(glb_path, reference_image_path=...)` to compare side-by-side.\n"
        "4. Fix any silhouette, proportion, or material discrepancies and re-render until accurate."
    )


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def build_procedural_glb(
    asset_name: str,
    parts: list[dict[str, Any]],
    output_dir: str = "./assets",
    center_xz: bool = True,
    ground_at_zero: bool = True,
) -> dict[str, Any]:
    """Assemble named PBR primitives, tubes, lathes, extrusions, and arrays into a Y-up GLB.

    Each part dict supports:
      - node_name (str, required), parent (str, optional for hierarchy)
      - shape (str, required): box, rounded_box, cylinder, sphere, capsule, cone, torus, tube, lathe, extrude
      - dimensions, profile (lathe), polygon (extrude), path (tube)
      - position ([x,y,z]), rotation_deg ([rx,ry,rz]), scale ([sx,sy,sz])
      - sections, subdivide (0-2), mirror_x, mirror_z, radial_repeat ({count, radius_offset})
      - color_hex or material (preset name or dict with preset/metallic/roughness/emissive_hex/opacity/texture/uv_scale)
    """
    try:
        clean_name = _validate_asset_name(asset_name)
        if not isinstance(parts, list) or not parts:
            raise ValidationError("parts must be a non-empty list of part dictionaries.")
        if len(parts) > _MAX_PARTS:
            raise ValidationError(f"parts exceeds maximum count of {_MAX_PARTS}.")

        scene = trimesh.Scene()
        seen_names: set[str] = set()

        def _add_unique(name: str, mesh_obj: trimesh.Trimesh, tf: np.ndarray, parent: str | None = None) -> None:
            final_name = name
            suffix = 1
            while final_name in seen_names:
                final_name = f"{name}_{suffix}"
                suffix += 1
            seen_names.add(final_name)
            parent_frame = parent if parent and parent in scene.graph.nodes else None
            scene.add_geometry(mesh_obj, node_name=final_name, geom_name=final_name, parent_node_name=parent_frame, transform=tf)

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                raise ValidationError(f"parts[{idx}] must be a dict.")
            node_name = str(part.get("node_name", "")).strip()
            if not node_name:
                raise ValidationError(f"parts[{idx}].node_name must be a non-empty string.")
            shape = str(part.get("shape", "")).lower().strip()
            if shape not in _ALLOWED_SHAPES:
                raise ValidationError(f"parts[{idx}].shape must be one of {sorted(_ALLOWED_SHAPES)}.")

            pos = _parse_vec3(part.get("position"), f"parts[{idx}].position", default=[0.0, 0.0, 0.0])
            rot_deg = _parse_vec3(part.get("rotation_deg"), f"parts[{idx}].rotation_deg", default=[0.0, 0.0, 0.0])
            scale = _parse_vec3(part.get("scale"), f"parts[{idx}].scale", default=[1.0, 1.0, 1.0])
            base_tf = _compose_transform(pos, rot_deg, scale)
            parent = str(part["parent"]).strip() if part.get("parent") else None

            mesh = _create_primitive_from_part(part, shape)
            _apply_part_material(mesh, part)

            radial = part.get("radial_repeat")
            if isinstance(radial, dict) and int(radial.get("count", 1)) > 1:
                count = max(2, min(64, int(radial["count"])))
                r_off = float(radial.get("radius_offset", 0.0))
                for k in range(count):
                    angle = (2.0 * math.pi * k) / count
                    ring_tf = rotation_matrix(angle, [0.0, 1.0, 0.0]) @ translation_matrix([r_off, 0.0, 0.0]) @ base_tf
                    _add_unique(f"{node_name}_{k}", mesh, ring_tf, parent=parent)
            else:
                _add_unique(node_name, mesh, base_tf, parent=parent)

            if part.get("mirror_x"):
                m_tf = _compose_transform([-pos[0], pos[1], pos[2]], [rot_deg[0], -rot_deg[1], -rot_deg[2]], scale)
                _add_unique(f"{node_name}_mx", mesh, m_tf, parent=parent)
            if part.get("mirror_z"):
                m_tf = _compose_transform([pos[0], pos[1], -pos[2]], [-rot_deg[0], -rot_deg[1], rot_deg[2]], scale)
                _add_unique(f"{node_name}_mz", mesh, m_tf, parent=parent)

        return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)
    except Exception as exc:
        return _error_response("build_procedural_glb", exc)


@mcp.tool()
def boolean_mesh_ops(
    asset_name: str,
    base_part: dict[str, Any],
    operations: list[dict[str, Any]],
    output_dir: str = "./assets",
    engine: str = "manifold",
    center_xz: bool = True,
    ground_at_zero: bool = True,
) -> dict[str, Any]:
    """Apply CSG boolean operations (difference, union, intersection) to carve holes/cutouts.

    Requires a CSG backend such as `manifold3d` (`uv sync --extra boolean`) or Blender.

    Args:
        asset_name: Output filename stem.
        base_part: Part dict describing the starting solid mesh.
        operations: List of dicts, each with:
            - op: 'difference' | 'union' | 'intersection'
            - part: Part dict for the cutter/addend mesh.
        output_dir: Destination folder for '<asset_name>.glb'.
        engine: trimesh boolean backend ('manifold', 'blender', or 'auto').
    """
    try:
        clean_name = _validate_asset_name(asset_name)
        if not isinstance(base_part, dict) or not isinstance(operations, list) or not operations:
            raise ValidationError("Provide a base_part dict and a non-empty operations list.")

        base_shape = str(base_part.get("shape", "")).lower().strip()
        mesh = _create_primitive_from_part(base_part, base_shape)
        b_tf = _compose_transform(
            _parse_vec3(base_part.get("position"), "base_part.position", [0, 0, 0]),
            _parse_vec3(base_part.get("rotation_deg"), "base_part.rotation_deg", [0, 0, 0]),
            _parse_vec3(base_part.get("scale"), "base_part.scale", [1, 1, 1]),
        )
        mesh.apply_transform(b_tf)

        chosen_engine = None if engine == "auto" else engine
        for idx, item in enumerate(operations):
            op = str(item.get("op", "difference")).lower().strip()
            if op not in {"difference", "union", "intersection"}:
                raise ValidationError(f"operations[{idx}].op must be difference/union/intersection.")
            p = item.get("part")
            if not isinstance(p, dict):
                raise ValidationError(f"operations[{idx}].part must be a dict.")
            cutter = _create_primitive_from_part(p, str(p.get("shape", "")).lower().strip())
            c_tf = _compose_transform(
                _parse_vec3(p.get("position"), f"op[{idx}].position", [0, 0, 0]),
                _parse_vec3(p.get("rotation_deg"), f"op[{idx}].rotation_deg", [0, 0, 0]),
                _parse_vec3(p.get("scale"), f"op[{idx}].scale", [1, 1, 1]),
            )
            cutter.apply_transform(c_tf)

            if op == "difference":
                mesh = trimesh.boolean.difference([mesh, cutter], engine=chosen_engine)
            elif op == "union":
                mesh = trimesh.boolean.union([mesh, cutter], engine=chosen_engine)
            else:
                mesh = trimesh.boolean.intersection([mesh, cutter], engine=chosen_engine)

        if mesh is None or len(mesh.faces) == 0:
            raise RuntimeError("Boolean operation resulted in an empty mesh.")
        mesh.fix_normals()
        _apply_part_material(mesh, base_part)
        scene = trimesh.Scene()
        scene.add_geometry(mesh, node_name=clean_name, geom_name=clean_name)
        return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)
    except Exception as exc:
        return _error_response("boolean_mesh_ops", exc)


@mcp.tool()
def compose_scene(
    asset_name: str,
    instances: list[dict[str, Any]],
    output_dir: str = "./assets",
    center_xz: bool = False,
    ground_at_zero: bool = True,
) -> dict[str, Any]:
    """Compose multiple existing .glb/.gltf assets into one unified Three.js scene GLB.

    Args:
        asset_name: Output scene filename stem.
        instances: List of dicts, each with:
            - glb_path (str, required): Path to source .glb/.gltf file.
            - instance_name (str, optional): Node prefix for the placed instance.
            - position ([x,y,z], optional), rotation_deg ([rx,ry,rz], optional), scale ([sx,sy,sz], optional).
    """
    try:
        clean_name = _validate_asset_name(asset_name)
        if not isinstance(instances, list) or not instances:
            raise ValidationError("instances must be a non-empty list.")

        scene = trimesh.Scene()
        for idx, inst in enumerate(instances):
            src = _resolve_existing_file(inst.get("glb_path", ""), {".glb", ".gltf"}, f"instances[{idx}].glb_path")
            prefix = str(inst.get("instance_name") or f"{src.stem}_{idx}").strip()
            tf = _compose_transform(
                _parse_vec3(inst.get("position"), f"instances[{idx}].position", [0, 0, 0]),
                _parse_vec3(inst.get("rotation_deg"), f"instances[{idx}].rotation_deg", [0, 0, 0]),
                _parse_vec3(inst.get("scale"), f"instances[{idx}].scale", [1, 1, 1]),
            )
            loaded = trimesh.load(str(src), force="scene")
            sub = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
            for node_name in sub.graph.nodes_geometry:
                sub_tf, geom_name = sub.graph.get(frame_to=node_name)
                geom = sub.geometry.get(geom_name)
                if geom is None:
                    continue
                unique_name = f"{prefix}__{node_name}"
                scene.add_geometry(geom, node_name=unique_name, geom_name=unique_name, transform=tf @ sub_tf)

        return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)
    except Exception as exc:
        return _error_response("compose_scene", exc)


@mcp.tool()
def generate_custom_mesh(
    asset_name: str,
    builder_code: str,
    output_dir: str = "./assets",
    center_xz: bool = True,
    ground_at_zero: bool = True,
) -> dict[str, Any]:
    """Execute restricted procedural trimesh/numpy/scipy code and export a Y-up GLB.

    The script MUST assign a `trimesh.Trimesh` or `trimesh.Scene` to `scene_or_mesh`.
    Pre-loaded helpers: `trimesh`, `np`, `numpy`, `scipy`, `ndimage`, `math`,
    `make_pbr_material`, `create_procedural_texture`, `apply_box_uvs`, `MATERIAL_PRESETS`.
    """
    try:
        clean_name = _validate_asset_name(asset_name)
        tree = _validate_builder_ast(builder_code)
        import scipy

        sandbox_globals: dict[str, Any] = {
            "__builtins__": _make_restricted_builtins(),
            "trimesh": trimesh,
            "np": np,
            "numpy": np,
            "scipy": scipy,
            "ndimage": ndimage,
            "math": math,
            "make_pbr_material": make_pbr_material,
            "create_procedural_texture": create_procedural_texture,
            "apply_box_uvs": apply_box_uvs,
            "MATERIAL_PRESETS": MATERIAL_PRESETS,
        }
        exec(compile(tree, filename="<builder_code>", mode="exec"), sandbox_globals, sandbox_globals)

        if "scene_or_mesh" not in sandbox_globals:
            raise ValidationError("builder_code must assign a trimesh.Trimesh or trimesh.Scene to 'scene_or_mesh'.")
        result = sandbox_globals["scene_or_mesh"]
        if isinstance(result, trimesh.Trimesh):
            if len(result.faces) == 0:
                raise ValidationError("Generated Trimesh has no faces.")
            scene = trimesh.Scene()
            scene.add_geometry(result, node_name=clean_name, geom_name=clean_name)
        elif isinstance(result, trimesh.Scene):
            if result.is_empty:
                raise ValidationError("Generated Scene is empty.")
            scene = result
        else:
            raise ValidationError(f"'scene_or_mesh' must be Trimesh or Scene, got {type(result).__name__}.")
        return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)
    except Exception as exc:
        return _error_response("generate_custom_mesh", exc)


@mcp.tool()
def analyze_reference_image(image_path: str, profile_samples: int = 24) -> dict[str, Any]:
    """Analyze a reference image to extract palette, aspect ratio, symmetry, roughness, and lathe profile."""
    try:
        src = _resolve_existing_file(image_path, {".png", ".jpg", ".jpeg", ".webp", ".bmp"}, "image_path")
        img = Image.open(src).convert("RGB")
        orig_w, orig_h = img.size
        scale = min(1.0, 320.0 / max(orig_w, orig_h))
        rgb = np.asarray(img.resize((max(32, int(orig_w * scale)), max(32, int(orig_h * scale))), Image.Resampling.BILINEAR), dtype=np.uint8)
        mask = _foreground_mask(rgb)

        ys, xs = np.where(mask)
        crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        ch, cw = crop.shape
        aspect = float(cw) / max(float(ch), 1.0)
        flipped = np.fliplr(crop)
        symmetry = float(np.logical_and(crop, flipped).sum()) / max(float(np.logical_or(crop, flipped).sum()), 1.0)

        n_samples = max(8, min(64, int(profile_samples)))
        profile: list[list[float]] = []
        for i in range(n_samples):
            frac = i / (n_samples - 1)
            row = int(round((1.0 - frac) * (ch - 1)))
            hits = np.where(crop[row])[0]
            half_w = 0.5 * float(hits[-1] - hits[0] + 1) / max(float(ch), 1.0) if len(hits) else 0.0
            profile.append([round(max(half_w, 0.002), 4), round(frac, 4)])

        fg = rgb[mask].astype(float) / 255.0
        luma = 0.2126 * fg[:, 0] + 0.7152 * fg[:, 1] + 0.0722 * fg[:, 2]
        suggested_roughness = round(max(0.12, min(0.90, 0.72 - float(np.mean(luma > 0.88)) * 1.4)), 2)

        return {
            "ok": True,
            "image_path": str(src),
            "original_size": [orig_w, orig_h],
            "foreground_aspect_w_over_h": round(aspect, 4),
            "bilateral_symmetry_score": round(symmetry, 3),
            "dominant_palette": _extract_palette(rgb, mask, k=5),
            "suggested_roughness": suggested_roughness,
            "lathe_profile_ry": profile,
            "recommendation": (
                "Strong bilateral symmetry — consider shape='lathe' or mirror_x=True."
                if symmetry >= 0.82
                else "Asymmetric subject — compose multiple named parts or use generate_custom_mesh / relief."
            ),
        }
    except Exception as exc:
        return _error_response("analyze_reference_image", exc)


@mcp.tool()
def reconstruct_mesh_from_image(
    asset_name: str,
    image_path: str,
    mode: str = "relief",
    depth: float = 0.22,
    resolution: int = 128,
    output_dir: str = "./assets",
    center_xz: bool = True,
    ground_at_zero: bool = True,
) -> dict[str, Any]:
    """Convert a reference image directly into a watertight UV-textured GLB ('relief' or 'lathe')."""
    try:
        clean_name = _validate_asset_name(asset_name)
        src = _resolve_existing_file(image_path, {".png", ".jpg", ".jpeg", ".webp", ".bmp"}, "image_path")
        mode = mode.lower().strip()
        if mode not in {"relief", "lathe"}:
            raise ValidationError("mode must be 'relief' or 'lathe'.")

        img = Image.open(src).convert("RGB")
        if mode == "lathe":
            analysis = analyze_reference_image(str(src), profile_samples=max(12, min(64, int(resolution))))
            if not analysis.get("ok"):
                return analysis
            mesh = _build_lathe(analysis["lathe_profile_ry"], sections=64)
            palette = analysis.get("dominant_palette") or [{"hex": "#CBD5E1"}]
            make_pbr_material(color_hex=palette[0]["hex"], roughness=analysis.get("suggested_roughness", 0.45), metallic=0.0, mesh=mesh)
            scene = trimesh.Scene()
            scene.add_geometry(mesh, node_name=clean_name, geom_name=clean_name)
            return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)

        res = max(32, min(256, int(resolution)))
        w_orig, h_orig = img.size
        gw, gh = (res, max(16, int(round(res * h_orig / w_orig)))) if w_orig >= h_orig else (max(16, int(round(res * w_orig / h_orig))), res)
        gray = ndimage.gaussian_filter(np.asarray(img.resize((gw, gh), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32) / 255.0, sigma=0.8)

        aspect = float(gw) / float(gh)
        xx, yy = np.meshgrid(np.linspace(-0.5 * aspect, 0.5 * aspect, gw), np.linspace(0.5, -0.5, gh))
        verts = np.vstack([
            np.column_stack([xx.ravel(), yy.ravel(), (gray * float(depth)).ravel()]),
            np.column_stack([xx.ravel(), yy.ravel(), np.full(gw * gh, -max(float(depth) * 0.25, 0.02))]),
        ])
        n_front = gw * gh
        ux, vy = np.meshgrid(np.linspace(0.0, 1.0, gw), np.linspace(1.0, 0.0, gh))
        uv_f = np.column_stack([ux.ravel(), vy.ravel()])
        uvs = np.vstack([uv_f, uv_f])

        faces: list[list[int]] = []
        for r in range(gh - 1):
            for c in range(gw - 1):
                a, b, d, e = r * gw + c, r * gw + c + 1, (r + 1) * gw + c, (r + 1) * gw + c + 1
                faces.extend([[a, d, b], [b, d, e], [a + n_front, b + n_front, d + n_front], [b + n_front, e + n_front, d + n_front]])
        for c in range(gw - 1):
            t0, t1, b0, b1 = c, c + 1, (gh - 1) * gw + c, (gh - 1) * gw + c + 1
            faces.extend([[t0, t1, t0 + n_front], [t1, t1 + n_front, t0 + n_front], [b0, b0 + n_front, b1], [b1, b0 + n_front, b1 + n_front]])
        for r in range(gh - 1):
            l0, l1, r0, r1 = r * gw, (r + 1) * gw, r * gw + gw - 1, (r + 1) * gw + gw - 1
            faces.extend([[l0, l0 + n_front, l1], [l1, l0 + n_front, l1 + n_front], [r0, r1, r0 + n_front], [r1, r1 + n_front, r0 + n_front]])

        mat = PBRMaterial(baseColorTexture=img.resize((min(1024, w_orig), min(1024, h_orig)), Image.Resampling.LANCZOS), metallicFactor=0.0, roughnessFactor=0.65)
        mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)
        mesh.fix_normals()
        mesh.visual = TextureVisuals(uv=uvs, material=mat)
        scene = trimesh.Scene()
        scene.add_geometry(mesh, node_name=clean_name, geom_name=clean_name)
        return _export_and_summarize(scene, output_dir, clean_name, center_xz, ground_at_zero)
    except Exception as exc:
        return _error_response("reconstruct_mesh_from_image", exc)


@mcp.tool()
def optimize_glb(
    glb_path: str,
    output_path: str = "",
    target_faces_per_node: int = 0,
    weld_vertices: bool = True,
    fix_normals: bool = True,
    recenter_ground: bool = True,
) -> dict[str, Any]:
    """Optimize an existing GLB for Three.js: weld vertices, clean degenerates, fix normals, and optionally decimate."""
    try:
        src = _resolve_existing_file(glb_path, {".glb", ".gltf"}, "glb_path")
        dst = Path(output_path).expanduser().resolve() if output_path and output_path.strip() else src.with_name(f"{src.stem}_opt.glb")
        dst.parent.mkdir(parents=True, exist_ok=True)

        before_bytes = src.stat().st_size
        loaded = trimesh.load(str(src), force="scene")
        scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
        before_stats = _collect_scene_stats(scene)
        decimation_notes: list[str] = []

        for geom_name, geom in list(scene.geometry.items()):
            if not hasattr(geom, "faces") or len(geom.faces) == 0:
                continue
            if weld_vertices:
                geom.merge_vertices()
            geom.remove_unreferenced_vertices()
            if fix_normals:
                geom.fix_normals()
            if target_faces_per_node > 0 and len(geom.faces) > target_faces_per_node:
                try:
                    simplified = geom.simplify_quadric_decimation(face_count=int(target_faces_per_node))
                    simplified.visual = geom.visual if len(simplified.vertices) == len(geom.vertices) else simplified.visual
                    scene.geometry[geom_name] = simplified
                except Exception as dec_exc:
                    decimation_notes.append(f"{geom_name}: decimation skipped ({type(dec_exc).__name__})")

        if recenter_ground:
            _normalize_scene(scene, center_xz=True, ground_at_zero=True)
        glb_bytes = scene.export(file_type="glb")
        dst.write_bytes(glb_bytes)
        after_stats = _collect_scene_stats(scene)

        return {
            "ok": True,
            "glb_path": str(dst),
            "before_triangles": before_stats["total_triangles"],
            "after_triangles": after_stats["total_triangles"],
            "before_bytes": before_bytes,
            "after_bytes": len(glb_bytes),
            "size_reduction_pct": round(100.0 * (before_bytes - len(glb_bytes)) / max(before_bytes, 1), 1),
            "notes": decimation_notes,
        }
    except Exception as exc:
        return _error_response("optimize_glb", exc)


@mcp.tool()
def inspect_glb(glb_path: str) -> dict[str, Any]:
    """Load an existing GLB/GLTF file and return triangle/vertex counts, bounds, PBR materials, and node graph."""
    try:
        path = _resolve_existing_file(glb_path, {".glb", ".gltf"}, "glb_path")
        loaded = trimesh.load(str(path), force="scene")
        scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
        return {"ok": True, "glb_path": str(path), "file_size_bytes": path.stat().st_size, **_collect_scene_stats(scene)}
    except Exception as exc:
        return _error_response("inspect_glb", exc)


@mcp.tool()
def render_turntable_preview(
    glb_path: str,
    output_png: str = "",
    mode: str = "quad",
    wireframe: bool = False,
    reference_image_path: str = "",
    save_gif: bool = False,
    gif_frames: int = 24,
) -> str:
    """Render a headless multi-view PNG (with Y=0 floor grid, optional wireframe & reference image) or 360° GIF."""
    try:
        src = _resolve_existing_file(glb_path, {".glb", ".gltf"}, "glb_path")
        dst = Path(output_png).expanduser().resolve() if output_png and output_png.strip() else src.with_name(f"{src.stem}_preview.png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        loaded = trimesh.load(str(src), force="scene")
        scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
        _render_preview_png(scene, dst, mode=mode, wireframe=wireframe, reference_image_path=reference_image_path)
        if save_gif:
            gif_path = dst.with_name(f"{dst.stem}_turntable.gif")
            _render_turntable_gif(scene, gif_path, frames=gif_frames)
            return json.dumps({"ok": True, "preview_png": str(dst), "turntable_gif": str(gif_path)})
        return str(dst)
    except Exception as exc:
        return json.dumps(_error_response("render_turntable_preview", exc))


@mcp.tool()
def export_threejs_snippet(glb_path: str, component_name: str = "ModelAsset") -> dict[str, Any]:
    """Generate drop-in Vanilla Three.js and React Three Fiber loader snippets sized to the GLB bounds."""
    try:
        info = inspect_glb(glb_path)
        if not info.get("ok"):
            return info
        ext = info["bounding_box_size"]
        ctr = info["center_offset"]
        radius = 0.5 * math.sqrt(ext[0] ** 2 + ext[1] ** 2 + ext[2] ** 2)
        cam_dist = round(max(radius * 2.6, 0.8), 2)
        filename = Path(glb_path).name
        nodes = [n["node_name"] for n in info["nodes"]]

        vanilla_js = (
            "import * as THREE from 'three';\n"
            "import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';\n\n"
            f"const loader = new GLTFLoader();\n"
            f"loader.load('/assets/{filename}', (gltf) => {{\n"
            "  const model = gltf.scene;\n"
            "  model.traverse((child) => {\n"
            "    if (child.isMesh) { child.castShadow = true; child.receiveShadow = true; }\n"
            "  });\n"
            "  scene.add(model);\n"
            f"  camera.position.set({cam_dist}, {round(ctr[1] + ext[1] * 0.45, 2)}, {cam_dist});\n"
            f"  camera.lookAt({round(ctr[0], 3)}, {round(ctr[1], 3)}, {round(ctr[2], 3)});\n"
            "});\n"
        )

        r3f_tsx = (
            "import React from 'react';\n"
            "import { useGLTF } from '@react-three/drei';\n\n"
            f"export function {component_name}(props) {{\n"
            f"  const {{ scene }} = useGLTF('/assets/{filename}');\n"
            "  scene.traverse((obj) => {\n"
            "    if (obj.isMesh) { obj.castShadow = true; obj.receiveShadow = true; }\n"
            "  });\n"
            "  return <primitive object={scene} {...props} />;\n"
            "}\n"
            f"useGLTF.preload('/assets/{filename}');\n"
        )

        return {
            "ok": True,
            "glb_path": info["glb_path"],
            "recommended_camera_position": [cam_dist, round(ctr[1] + ext[1] * 0.45, 2), cam_dist],
            "recommended_target": [round(ctr[0], 3), round(ctr[1], 3), round(ctr[2], 3)],
            "node_names": nodes,
            "vanilla_threejs": vanilla_js,
            "react_three_fiber": r3f_tsx,
        }
    except Exception as exc:
        return _error_response("export_threejs_snippet", exc)


@mcp.tool()
def run_blender_script(
    asset_name: str,
    script_code: str,
    output_dir: str = "./assets",
    render_preview: bool = True,
) -> dict[str, Any]:
    """Execute a headless Blender (`bpy`) script for photorealistic modeling & GLB export."""
    try:
        clean_name = _validate_asset_name(asset_name)
        blender_bin = shutil.which("blender")
        if not blender_bin:
            raise ValidationError(
                "Blender executable not found on PATH. Install Blender to use run_blender_script "
                "('brew install --cask blender', 'apt install blender', or 'winget install BlenderFoundation.Blender')."
            )
        if not isinstance(script_code, str) or not script_code.strip():
            raise ValidationError("script_code must be a non-empty Python string.")

        out_glb = _resolve_output_path(output_dir, clean_name, ext=".glb")
        out_png = out_glb.with_name(f"{clean_name}_blender_preview.png")
        wrapper = f"import os\nEXPORT_GLB_PATH = {str(out_glb)!r}\nEXPORT_PREVIEW_PATH = {str(out_png)!r}\n" + script_code

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(wrapper)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run([blender_bin, "--background", "--python", str(tmp_path)], capture_output=True, text=True, timeout=300, check=False)
        finally:
            tmp_path.unlink(missing_ok=True)

        if proc.returncode != 0 or not out_glb.is_file():
            raise RuntimeError(f"Blender exited with code {proc.returncode}. stderr tail: {proc.stderr[-1200:]}")
        result = inspect_glb(str(out_glb))
        if render_preview and out_png.is_file():
            result["preview_png"] = str(out_png)
        return result
    except Exception as exc:
        return _error_response("run_blender_script", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the threejs-asset-forge MCP server.")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if hasattr(mcp, "settings"):
            mcp.settings.host = args.host
            mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
