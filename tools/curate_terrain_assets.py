"""Curate, clean, harmonize, and synthesize painterly tabletop battlemap terrain assets.

Subcommands:
    python tools/curate_terrain_assets.py build [--warehouse <dir>] [--stage-dir <dir>]
        [--manifest-out <path>] [--catalog-sheet <path>]
    python tools/curate_terrain_assets.py sheets [--warehouse <dir>] [--out-dir <dir>]

Every asset produced in `assets/terrain/clutter/` and `assets/terrain/palette/` is:
  - 90-degree overhead painterly tabletop battlemap art (`docs/design/visual_style_guide.md` §3)
  - Open-licensed / Game-Director-approved redistributable warehouse source or procedural synthesis
  - Alpha-cleaned and edge-decontaminated (premultiplied-safe RGB under alpha=0)
  - Explicitly attributed in `ATTRIBUTIONS.md`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
CLUTTER_DIR = REPO_ROOT / "assets" / "terrain" / "clutter"
PALETTE_DIR = REPO_ROOT / "assets" / "terrain" / "palette"
DEFAULT_WAREHOUSE = REPO_ROOT / "assets" / "library"
FALLBACK_WAREHOUSE = Path(r"C:\Users\olive\Documents\Zeta\assets\library")

PALETTE_SIZE = 512
INK_COLOR = np.array([27.0, 24.0, 20.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Deterministic Noise & Seamless Texture Primitives
# ---------------------------------------------------------------------------


def periodic_fbm(
    size: int,
    min_freq: int = 2,
    max_freq: int = 96,
    beta: float = 1.75,
    anisotropy: tuple[float, float] = (1.0, 1.0),
    angle_rad: float = 0.0,
    seed: int = 1,
) -> np.ndarray:
    """Exact 2D periodic (toroidal) fractal noise in [0, 1] via spectral synthesis."""
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(size) * size
    kx = np.fft.rfftfreq(size) * size
    gx, gy = np.meshgrid(kx, ky)

    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    rx = (gx * ca + gy * sa) / max(anisotropy[0], 1e-3)
    ry = (-gx * sa + gy * ca) / max(anisotropy[1], 1e-3)
    k = np.hypot(rx, ry)

    amp = np.zeros_like(k, dtype=np.float64)
    mask = (k >= min_freq) & (k <= max_freq)
    amp[mask] = np.power(k[mask], -beta)

    phases = rng.uniform(0.0, 2.0 * math.pi, size=k.shape)
    mag = rng.normal(0.0, 1.0, size=k.shape) * amp
    spectrum = mag * (np.cos(phases) + 1j * np.sin(phases))
    field = np.fft.irfft2(spectrum, s=(size, size)).astype(np.float32)
    lo, hi = float(field.min()), float(field.max())
    if hi - lo < 1e-6:
        return np.full((size, size), 0.5, dtype=np.float32)
    return (field - lo) / (hi - lo)


def periodic_warp_sample(field: np.ndarray, wy: np.ndarray, wx: np.ndarray) -> np.ndarray:
    """Sample a 2D periodic field with exact period `N` bilinear wrap (`0` wraps to `N`, not `N-1`)."""
    n = field.shape[0]
    yy, xx = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    py = (yy + wy) % n
    px = (xx + wx) % n
    y0 = np.floor(py).astype(np.int32) % n
    x0 = np.floor(px).astype(np.int32) % n
    y1 = (y0 + 1) % n
    x1 = (x0 + 1) % n
    fy = py - np.floor(py)
    fx = px - np.floor(px)
    c00 = field[y0, x0]
    c10 = field[y0, x1]
    c01 = field[y1, x0]
    c11 = field[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def warped_fbm(size: int, seed: int, min_freq: int = 2, max_freq: int = 64, warp_px: float = 18.0) -> np.ndarray:
    """Domain-warped periodic fBm for organic painterly variation."""
    base = periodic_fbm(size, min_freq=min_freq, max_freq=max_freq, beta=1.65, seed=seed)
    wx = (periodic_fbm(size, min_freq=2, max_freq=16, beta=1.9, seed=seed + 101) - 0.5) * 2.0 * warp_px
    wy = (periodic_fbm(size, min_freq=2, max_freq=16, beta=1.9, seed=seed + 202) - 0.5) * 2.0 * warp_px
    warped = periodic_warp_sample(base, wy, wx)
    lo, hi = float(warped.min()), float(warped.max())
    return (warped - lo) / max(hi - lo, 1e-6)


def make_toroidal_seamless(rgb: np.ndarray, flatten_sigma: float = 42.0) -> np.ndarray:
    """Convert any RGB image into an exact wrap-seamless 512x512 RGB array with flattened macro blotches."""
    h, w, _ = rgb.shape
    if (w, h) != (PALETTE_SIZE, PALETTE_SIZE):
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
        rgb = np.asarray(im.resize((PALETTE_SIZE, PALETTE_SIZE), Image.Resampling.LANCZOS), dtype=np.float32)
    else:
        rgb = rgb.astype(np.float32)

    # Flatten low-frequency illumination lumps that cause visible 2x2 checker grids
    if flatten_sigma > 0:
        low = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=flatten_sigma, mode="reflect") for c in range(3)], axis=-1)
        mean_col = rgb.mean(axis=(0, 1), keepdims=True)
        rgb = rgb - low + mean_col

    # Dual-offset raised-cosine diamond/radial blend -> exact periodic wrap at x=0/512 and y=0/512
    n = PALETTE_SIZE
    u = np.arange(n, dtype=np.float32) / n
    wx = 0.5 - 0.5 * np.cos(2.0 * math.pi * u)
    wy = 0.5 - 0.5 * np.cos(2.0 * math.pi * u)
    weight = np.outer(wy, wx)[..., None]  # 0 on all 4 borders, 1 at center!
    # Normalize blend power so variance stays constant across center and seam
    shifted = np.roll(np.roll(rgb, n // 2, axis=0), n // 2, axis=1)
    mean_c = rgb.mean(axis=(0, 1), keepdims=True)
    d1 = rgb - mean_c
    d2 = shifted - mean_c
    denom = np.sqrt(weight * weight + (1.0 - weight) * (1.0 - weight))
    blended = mean_c + (weight * d1 + (1.0 - weight) * d2) / denom
    return np.clip(blended, 0.0, 255.0)


# ---------------------------------------------------------------------------
# Alpha Cleaning, Edge Decontamination & Painterly Color Harmonization
# ---------------------------------------------------------------------------


def decontaminate_rgba(rgba: np.ndarray, alpha_cutoff: int = 12) -> np.ndarray:
    """Strip edge halos and propagate clean interior RGB into semi-transparent and zero-alpha texels."""
    arr = rgba.astype(np.float32).copy()
    alpha = arr[..., 3]
    # Clean faint alpha dust
    alpha = np.where(alpha < alpha_cutoff, 0.0, alpha)
    # Soft ramp just above cutoff to avoid jagged 1-bit fringes
    ramp = np.clip((alpha - alpha_cutoff) / max(28.0 - alpha_cutoff, 1.0), 0.0, 1.0)
    alpha = np.where(alpha < 28.0, alpha * ramp, alpha)

    core = alpha >= 210.0
    eroded = ndimage.binary_erosion(core, iterations=2)
    if eroded.sum() < 16:
        eroded = alpha >= 128.0
    if eroded.sum() >= 4:
        _, indices = ndimage.distance_transform_edt(~eroded, return_indices=True)
        nearest_rgb = arr[..., :3][indices[0], indices[1]]
        # Replace RGB in all non-eroded pixels (semi-transparent border + alpha=0) with clean interior color
        blend = np.clip((alpha - 90.0) / 130.0, 0.0, 1.0)[..., None]
        blend = np.where(eroded[..., None], 1.0, blend * 0.65)
        arr[..., :3] = arr[..., :3] * blend + nearest_rgb * (1.0 - blend)

    arr[..., 3] = np.clip(alpha, 0.0, 255.0)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def trim_and_fit_rgba(rgba: np.ndarray, max_dim: int, pad_frac: float = 0.05) -> np.ndarray:
    """Trim excess transparent margin while preserving aspect ratio and sensible center."""
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 10)
    if len(xs) == 0:
        return rgba
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = rgba[y0:y1, x0:x1]
    ch, cw = cropped.shape[:2]
    pad_x = max(4, int(cw * pad_frac))
    pad_y = max(4, int(ch * pad_frac))
    padded = np.zeros((ch + 2 * pad_y, cw + 2 * pad_y if False else cw + 2 * pad_x, 4), dtype=np.uint8)
    padded[pad_y : pad_y + ch, pad_x : pad_x + cw] = cropped
    # Propagate edge RGB into the new padding border so alpha=0 stays clean
    padded = decontaminate_rgba(padded, alpha_cutoff=10)

    ph, pw = padded.shape[:2]
    if max(ph, pw) > max_dim:
        scale = max_dim / float(max(ph, pw))
        nw, nh = max(16, int(round(pw * scale))), max(16, int(round(ph * scale)))
        # Premultiplied Lanczos downsample prevents dark/bright fringes!
        flt = padded.astype(np.float32)
        a01 = flt[..., 3:4] / 255.0
        pre = np.concatenate([flt[..., :3] * a01, flt[..., 3:4]], axis=-1)
        pre_im = [
            np.asarray(
                Image.fromarray(np.clip(pre[..., c], 0, 255).astype(np.uint8), mode="L").resize(
                    (nw, nh), Image.Resampling.LANCZOS
                ),
                dtype=np.float32,
            )
            for c in range(4)
        ]
        pre_s = np.stack(pre_im, axis=-1)
        a_out = np.clip(pre_s[..., 3:4], 0.0, 255.0)
        safe_denom = np.maximum(a_out / 255.0, 1.0 / 255.0)
        rgb_out = np.where(a_out > 1.0, pre_s[..., :3] / safe_denom, 0.0)
        out = np.concatenate([np.clip(rgb_out, 0, 255), a_out], axis=-1).astype(np.uint8)
        return decontaminate_rgba(out, alpha_cutoff=10)
    return padded


def harmonize_painterly_sprite(
    rgba: np.ndarray,
    sat_scale: float = 1.0,
    val_scale: float = 1.0,
    gamma: float = 1.0,
    warm_shift: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ink_strength: float = 0.42,
    ao_rim: float = 0.18,
) -> np.ndarray:
    """Harmonize color/value to Zeta's tabletop palette and add subtle hand-inked contour cohesion."""
    arr = rgba.astype(np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3] / 255.0

    # Saturation adjustment in perceptual luma space
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    chroma = rgb - luma[..., None]
    # Tame radioactive neon greens (where G vastly exceeds R and B)
    neon_green = np.clip((rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2]) - 0.18) * 2.2, 0.0, 0.45)
    rgb = luma[..., None] + chroma * sat_scale * (1.0 - 0.45 * neon_green[..., None])
    # Warm olive shift on overly electric greens
    rgb[..., 0] += neon_green * 0.08
    rgb[..., 2] -= neon_green * 0.05

    rgb = np.clip(rgb, 0.0, 1.0)
    if gamma != 1.0:
        rgb = np.power(rgb, gamma)
    rgb *= val_scale
    rgb[..., 0] *= warm_shift[0]
    rgb[..., 1] *= warm_shift[1]
    rgb[..., 2] *= warm_shift[2]

    # Subtle painterly micro-sharpen (unsharp mask on interior RGB)
    blur = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=1.2) for c in range(3)], axis=-1)
    rgb = np.clip(rgb + (rgb - blur) * 0.28, 0.0, 1.0)

    # Soft peripheral ambient occlusion + delicate dark walnut ink rim on opaque silhouette
    mask = alpha > 0.35
    if mask.sum() > 32 and (ink_strength > 0 or ao_rim > 0):
        edt = ndimage.distance_transform_edt(mask).astype(np.float32)
        # Directional SE shadow bias so SE edge gets slightly deeper ink/AO
        gy, gx = np.gradient(ndimage.gaussian_filter(alpha, sigma=1.5))
        se_facing = np.clip((-gx - gy) * 1.4, 0.0, 1.0)
        rim_ao = (1.0 - np.clip(edt / 7.0, 0.0, 1.0)) * ao_rim * (0.65 + 0.55 * se_facing)
        rgb *= 1.0 - rim_ao[..., None]

        ink_band = np.clip(1.65 + 0.85 * se_facing - edt, 0.0, 1.0) * (alpha > 0.25)
        ink_mix = np.clip(ink_band * ink_strength, 0.0, 0.82)[..., None]
        rgb = rgb * (1.0 - ink_mix) + (INK_COLOR / 255.0) * ink_mix

    out = np.concatenate([np.clip(rgb * 255.0, 0, 255), np.clip(alpha * 255.0, 0, 255)[..., None]], axis=-1)
    return decontaminate_rgba(out.astype(np.uint8), alpha_cutoff=10)


# ---------------------------------------------------------------------------
# Painterly Battlemap Hero Sprite Synthesizers
# ---------------------------------------------------------------------------


def shade_height_painterly(
    height: np.ndarray,
    mask: np.ndarray,
    base_rgb: np.ndarray,
    ink_creases: np.ndarray | None = None,
    bevel_strength: float = 0.42,
    outer_ink_px: float = 2.1,
    seed: int = 1,
) -> np.ndarray:
    """Light a heightfield from NW (-0.65, -0.65, 0.4) with warm sun, cool shadow, AO, and walnut ink."""
    h_size, w_size = height.shape
    grain = warped_fbm(max(h_size, w_size), seed=seed + 77, min_freq=6, max_freq=96, warp_px=8.0)[:h_size, :w_size]

    h_smooth = ndimage.gaussian_filter(height, sigma=1.35) + (grain - 0.5) * 0.06
    gy, gx = np.gradient(h_smooth)
    scale_n = 4.2
    nx = -gx * scale_n
    ny = -gy * scale_n
    nz = np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    # NW sunlight
    lx, ly, lz = -0.62, -0.62, 0.48
    ndotl = nx * lx + ny * ly + nz * lz
    lit = np.clip((ndotl - 0.48) * bevel_strength, -0.38, 0.36)

    rgb = base_rgb.copy().astype(np.float32)
    # Warm sunlit NW shift, cool deep shadow SE shift
    sun_pos = np.clip(lit, 0.0, 1.0)[..., None]
    shd_neg = np.clip(-lit, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 + sun_pos * np.array([1.08, 1.04, 0.86])) - rgb * shd_neg * np.array([0.82, 0.78, 0.68])
    # Painterly brushstroke value modulation
    stroke = periodic_fbm(max(h_size, w_size), min_freq=8, max_freq=80, beta=1.55, anisotropy=(2.2, 0.8), angle_rad=0.6, seed=seed + 313)[:h_size, :w_size]
    rgb *= (0.90 + 0.20 * stroke)[..., None]

    # Silhouette anti-aliased alpha & variable-width hand-inked outer contour
    edt_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    edt_out = ndimage.distance_transform_edt(~mask).astype(np.float32)
    sdf = edt_in - edt_out
    alpha = np.clip(sdf + 0.65, 0.0, 1.0)

    se_rim = np.clip((gx + gy) * 1.5, 0.0, 1.0)
    wobble = (grain - 0.5) * 0.75
    ink_w = outer_ink_px + 0.95 * se_rim + wobble
    outer_ink = np.clip(ink_w - edt_in + 0.5, 0.0, 1.0) * (alpha > 0.05)

    total_ink = outer_ink
    if ink_creases is not None:
        total_ink = np.maximum(total_ink, np.clip(ink_creases, 0.0, 1.0))

    ink_a = np.clip(total_ink * 0.88, 0.0, 0.92)[..., None]
    rgb = rgb * (1.0 - ink_a) + INK_COLOR * ink_a

    rgba = np.concatenate([np.clip(rgb, 0, 255), (alpha * 255.0)[..., None]], axis=-1).astype(np.uint8)
    return decontaminate_rgba(rgba, alpha_cutoff=8)


def synth_moss_overlay(
    rgb: np.ndarray,
    height: np.ndarray,
    ink: np.ndarray,
    moss_mask: np.ndarray,
    seed: int,
    palette: str = "woodland",
) -> None:
    """Paint bumpy hand-inked moss cushions onto `rgb`, `height`, and `ink` in-place."""
    if moss_mask.sum() < 12:
        return
    sz = max(rgb.shape[0], rgb.shape[1])
    bumps = warped_fbm(sz, seed=seed + 501, min_freq=10, max_freq=72, warp_px=7.0)[: rgb.shape[0], : rgb.shape[1]]
    macro = periodic_fbm(sz, min_freq=3, max_freq=14, beta=1.8, seed=seed + 509)[: rgb.shape[0], : rgb.shape[1]]
    edt = ndimage.distance_transform_edt(moss_mask).astype(np.float32)
    blend = np.clip(edt / 2.2, 0.0, 1.0)

    if palette == "woodland":
        c_dark = np.array([48.0, 68.0, 28.0], dtype=np.float32)
        c_mid = np.array([86.0, 114.0, 42.0], dtype=np.float32)
        c_hi = np.array([134.0, 156.0, 56.0], dtype=np.float32)
    else:  # coastal sea-moss
        c_dark = np.array([38.0, 58.0, 34.0], dtype=np.float32)
        c_mid = np.array([68.0, 92.0, 46.0], dtype=np.float32)
        c_hi = np.array([104.0, 124.0, 58.0], dtype=np.float32)

    t = np.clip(0.55 * bumps + 0.45 * macro, 0.0, 1.0)[..., None]
    m_col = np.where(t < 0.5, c_dark + (c_mid - c_dark) * (t * 2.0), c_mid + (c_hi - c_mid) * ((t - 0.5) * 2.0))
    # Dark crevice speckles inside moss pillow
    speck = np.clip((0.28 - bumps) * 3.0, 0.0, 0.55)[..., None]
    m_col *= 1.0 - speck

    rgb[:] = rgb * (1.0 - blend[..., None]) + m_col * blend[..., None]
    height[:] = height + blend * (0.14 + 0.12 * bumps)
    moss_edge = np.clip(1.8 - np.abs(edt - 1.0), 0.0, 1.0) * moss_mask
    ink[:] = np.maximum(ink, moss_edge * 0.72)


def keep_largest_components(mask: np.ndarray, max_count: int = 3, min_area: int = 240) -> np.ndarray:
    """Keep only cohesive cushions (`>= min_area`), eliminating scattered polka-dot specks."""
    labeled, n_comp = ndimage.label(mask)
    if n_comp == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, labeled, index=np.arange(1, n_comp + 1))
    ranked = sorted(
        [(float(sz), idx + 1) for idx, sz in enumerate(sizes) if sz >= min_area],
        reverse=True,
    )[:max_count]
    out = np.zeros_like(mask, dtype=bool)
    for _, comp_id in ranked:
        out |= labeled == comp_id
    return out


def synth_gnarled_root_trunk(seed: int, n_roots: int = 9, size: int = 512) -> np.ndarray:
    """Synthesize top-down spreading buttress-root forest trunk with 3D ridge shading & root-crotch AO."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5 + rng.uniform(-10, 10), size * 0.5 + rng.uniform(-10, 10)

    height = np.zeros((size, size), dtype=np.float32)
    wood_mask = np.zeros((size, size), dtype=bool)
    ink = np.zeros((size, size), dtype=np.float32)
    bark_grain = np.zeros((size, size), dtype=np.float32)
    cross_lit = np.zeros((size, size), dtype=np.float32)

    base_angles = np.linspace(0, 2 * math.pi, n_roots, endpoint=False) + rng.uniform(0, 2 * math.pi)
    base_angles += rng.uniform(-0.22, 0.22, size=n_roots)

    branches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, ang0 in enumerate(base_angles):
        reach = rng.uniform(size * 0.37, size * 0.45)
        w0 = rng.uniform(23.0, 32.0)
        bend1 = rng.uniform(-0.38, 0.38)
        bend2 = rng.uniform(-0.26, 0.26)
        ts = np.linspace(0.0, 1.0, 112)
        r = ts * reach
        ang = ang0 + bend1 * np.sin(ts * math.pi * 1.15) + bend2 * np.sin(ts * math.pi * 2.3 + 0.7)
        px = cx + np.cos(ang) * r
        py = cy + np.sin(ang) * r
        pw = w0 * np.power(1.0 - ts * 0.90, 1.15) + 2.0
        branches.append((px, py, pw, ts * reach))

        n_forks = 2 if idx % 2 == 0 else 1
        for f_i in range(n_forks):
            t_split = rng.uniform(0.36, 0.64)
            idx_s = int(t_split * (len(ts) - 1))
            fork_sign = 1.0 if (idx + f_i) % 2 == 0 else -1.0
            fork_ang0 = ang[idx_s] + fork_sign * rng.uniform(0.38, 0.68)
            sub_len = reach * rng.uniform(0.32, 0.48)
            sub_ts = np.linspace(0.0, 1.0, 60)
            sub_ang = fork_ang0 + fork_sign * rng.uniform(-0.25, 0.28) * np.sin(sub_ts * math.pi)
            spx = px[idx_s] + np.cos(sub_ang) * (sub_ts * sub_len)
            spy = py[idx_s] + np.sin(sub_ang) * (sub_ts * sub_len)
            spw = pw[idx_s] * 0.72 * np.power(1.0 - sub_ts * 0.92, 1.22) + 1.5
            branches.append((spx, spy, spw, ts[idx_s] * reach + sub_ts * sub_len))

    noise_w = warped_fbm(size, seed=seed + 19, min_freq=4, max_freq=48, warp_px=12.0)
    grain_ang = warped_fbm(size, seed=seed + 63, min_freq=8, max_freq=88, warp_px=9.0)

    # Rasterize each root spline with true cross-root normal lighting + flow-aligned bark furrows
    for b_idx, (px, py, pw, s_arc) in enumerate(branches):
        x_min = max(0, int(px.min() - pw.max() - 6))
        x_max = min(size, int(px.max() + pw.max() + 6))
        y_min = max(0, int(py.min() - pw.max() - 6))
        y_max = min(size, int(py.max() + pw.max() + 6))
        if x_max <= x_min or y_max <= y_min:
            continue
        sx_arr = px[::2]
        sy_arr = py[::2]
        sw_arr = pw[::2]
        ss_arr = s_arc[::2]
        tx = np.gradient(sx_arr)
        ty = np.gradient(sy_arr)
        tlen = np.hypot(tx, ty) + 1e-5
        tx, ty = tx / tlen, ty / tlen
        # Perpendicular unit normal across root spine
        nx_p, ny_p = -ty, tx

        sub_x = xx[y_min:y_max, x_min:x_max][..., None]
        sub_y = yy[y_min:y_max, x_min:x_max][..., None]
        dx_s = sub_x - sx_arr[None, None, :]
        dy_s = sub_y - sy_arr[None, None, :]
        dist = np.hypot(dx_s, dy_s)
        rel = dist / np.maximum(sw_arr[None, None, :], 1.0)
        best = np.argmin(rel, axis=-1)
        min_rel = np.take_along_axis(rel, best[..., None], axis=-1)[..., 0]
        local_n = noise_w[y_min:y_max, x_min:x_max]
        local_g = grain_ang[y_min:y_max, x_min:x_max]
        eff_rel = min_rel + (local_n - 0.5) * 0.16
        inside = eff_rel < 1.0
        if not inside.any():
            continue

        iy_grid, ix_grid = np.indices(best.shape)
        best_dx = dx_s[iy_grid, ix_grid, best]
        best_dy = dy_s[iy_grid, ix_grid, best]
        best_nx = nx_p[best]
        best_ny = ny_p[best]
        best_sw = sw_arr[best]
        best_arc = ss_arr[best]
        signed_cross = np.clip((best_dx * best_nx + best_dy * best_ny) / np.maximum(best_sw, 1.0), -1.0, 1.0)

        # Cross-root 3D buttress normal dotted with NW sunlight (-0.707, -0.707)
        out_nx = signed_cross * best_nx
        out_ny = signed_cross * best_ny
        nw_dot = -0.707 * out_nx - 0.707 * out_ny  # +1 on sunlit NW flank, -1 on shaded SE flank

        # Peaked buttress ridge crest + cylindrical roll
        ridge_crest = np.power(np.clip(1.0 - np.abs(signed_cross), 0.0, 1.0), 0.72)
        cyl_h = (0.55 * ridge_crest + 0.45 * np.sqrt(np.clip(1.0 - eff_rel * eff_rel, 0.0, 1.0))) * (
            0.54 + 0.38 * np.clip(best_sw / 30.0, 0.0, 1.2)
        )
        # Longitudinal bark ridges flowing strictly along `(best_arc, signed_cross)`!
        flow_phase = signed_cross * 9.5 + np.sin(best_arc * 0.065 + b_idx * 1.7) * 1.6 + (local_n - 0.5) * 3.2
        ridges = 0.54 * (0.5 + 0.5 * np.cos(flow_phase)) + 0.46 * local_g

        old_h = height[y_min:y_max, x_min:x_max]
        overlap = inside & wood_mask[y_min:y_max, x_min:x_max] & (eff_rel > 0.72) & (cyl_h > old_h - 0.06)
        ink[y_min:y_max, x_min:x_max] = np.where(overlap, np.maximum(ink[y_min:y_max, x_min:x_max], 0.74), ink[y_min:y_max, x_min:x_max])

        take = inside & (cyl_h >= old_h)
        height[y_min:y_max, x_min:x_max] = np.where(take, cyl_h, old_h)
        bark_grain[y_min:y_max, x_min:x_max] = np.where(take, ridges, bark_grain[y_min:y_max, x_min:x_max])
        cross_lit[y_min:y_max, x_min:x_max] = np.where(take, nw_dot, cross_lit[y_min:y_max, x_min:x_max])
        wood_mask[y_min:y_max, x_min:x_max] |= inside

    # Broad weathered central trunk crown with sculpted burls & radial buttress ridges
    dx, dy = xx - cx, yy - cy
    rad = np.hypot(dx, dy)
    ang_grid = np.arctan2(dy, dx)
    flute = 1.0 + 0.24 * np.cos(ang_grid * n_roots + 0.4) + 0.18 * (noise_w - 0.5)
    core_r = size * 0.122 * flute
    core_mask = rad < core_r
    core_blend = np.clip(1.0 - rad / np.maximum(core_r * 1.30, 1.0), 0.0, 1.0)
    burl_tex = warped_fbm(size, seed=seed + 149, min_freq=7, max_freq=52, warp_px=11.0)
    cleft_d = np.hypot((dx - 7.0) * 0.85, (dy + 5.0) * 1.25) + (noise_w - 0.5) * 13.0
    in_cleft = cleft_d < size * 0.032
    core_h = (
        0.66
        + 0.24 * np.clip(1.0 - (rad / np.maximum(core_r, 1.0)) ** 2, 0.0, 1.0)
        + 0.16 * burl_tex
        - np.where(in_cleft, 0.24, 0.0)
    )
    wood_mask |= core_mask
    height = np.maximum(height, np.where(core_mask, core_h, 0.0))
    core_nw = np.clip((-dx - dy) / np.maximum(core_r * 1.6, 1.0), -0.85, 0.85)
    cross_lit = cross_lit * (1.0 - core_blend) + core_nw * core_blend
    radial_bark = (
        0.46 * burl_tex
        + 0.34 * (0.5 + 0.5 * np.sin(ang_grid * (n_roots * 2.0) + noise_w * 5.8))
        + 0.20 * grain_ang
    )
    bark_grain = bark_grain * (1.0 - core_blend) + radial_bark * core_blend

    # Dark root-crotch forest-humus AO pockets tucked strictly inside tight root V-hollows
    closed_crotch = ndimage.binary_closing(wood_mask, structure=np.ones((19, 19)))
    dist_to_wood = ndimage.distance_transform_edt(~wood_mask).astype(np.float32)
    crotch_ao_mask = (~wood_mask) & closed_crotch & (rad < size * 0.25) & (dist_to_wood < 10.5)

    # 3-5 cohesive bumpy woodland moss cushions nestled in root hollows
    moss_field = warped_fbm(size, seed=seed + 131, min_freq=3, max_freq=14, warp_px=12.0)
    raw_moss = (
        ((~wood_mask) & (rad > size * 0.07) & (rad < size * 0.24) & (dist_to_wood < 11.5) & (moss_field > 0.56))
        | (wood_mask & (rad < size * 0.14) & (moss_field > 0.66) & (~in_cleft))
    )
    all_moss = keep_largest_components(
        ndimage.binary_opening(ndimage.binary_closing(raw_moss, iterations=2), iterations=1),
        max_count=5,
        min_area=180,
    )
    full_mask = wood_mask | crotch_ao_mask | all_moss

    # High-contrast warm weathered oak bark with sunlit NW ridges & deep umber SE flanks
    fine = periodic_fbm(size, min_freq=12, max_freq=120, beta=1.5, seed=seed + 88)
    c_bark_dark = np.array([34.0, 23.0, 15.0], dtype=np.float32)
    c_bark_mid = np.array([104.0, 78.0, 50.0], dtype=np.float32)
    c_bark_top = np.array([162.0, 130.0, 90.0], dtype=np.float32)

    t_wood = np.clip(0.32 * height + 0.34 * bark_grain + 0.28 * (cross_lit * 0.5 + 0.5) + 0.14 * fine - 0.06, 0.0, 1.0)[..., None]
    rgb = np.where(
        t_wood < 0.50,
        c_bark_dark + (c_bark_mid - c_bark_dark) * (t_wood / 0.50),
        c_bark_mid + (c_bark_top - c_bark_mid) * ((t_wood - 0.50) / 0.50),
    )
    # Deepen SE flank shadow & root-collar V-crotches (`lum ~ 0.09..0.14`)
    se_shade = np.clip(-cross_lit, 0.0, 1.0)[..., None]
    rgb *= 1.0 - 0.38 * se_shade
    rgb = np.where(in_cleft[..., None], np.array([52.0, 36.0, 23.0], dtype=np.float32) * (0.75 + 0.35 * burl_tex[..., None]), rgb)
    rgb = np.where(crotch_ao_mask[..., None], np.array([22.0, 25.0, 15.0], dtype=np.float32), rgb)

    wood_edt = ndimage.distance_transform_edt(wood_mask).astype(np.float32)
    fissure = np.clip((0.28 - bark_grain) * 4.2, 0.0, 0.74) * wood_mask * (wood_edt > 2.0)
    cleft_edt = ndimage.distance_transform_edt(~in_cleft).astype(np.float32)
    cleft_ink = np.clip(2.0 - cleft_edt, 0.0, 1.0) * core_mask * 0.78
    ink = np.maximum(np.maximum(ink, fissure), cleft_ink)
    synth_moss_overlay(rgb, height, ink, all_moss, seed=seed + 17)

    out = shade_height_painterly(height, full_mask, rgb, ink_creases=ink, bevel_strength=0.58, outer_ink_px=2.2, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.04)


def synth_billowing_canopy(
    seed: int,
    style: str = "temperate_olive",
    size: int = 512,
) -> np.ndarray:
    """Synthesize botanical multi-bough leafy tree crown from ~420 overlapping compound leaf branchlets."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5

    palettes = {
        "temperate_olive": (
            np.array([24.0, 46.0, 24.0]),   # Rich painterly woodland shadow (never near-black)
            np.array([42.0, 72.0, 29.0]),   # Rich emerald-olive midtone
            np.array([74.0, 106.0, 38.0]),  # Woodland olive-emerald
            np.array([124.0, 146.0, 50.0]), # Warm sunlit olive-gold NW crest
        ),
        "temperate_emerald": (
            np.array([24.0, 46.0, 24.0]),
            np.array([36.0, 70.0, 31.0]),
            np.array([66.0, 102.0, 40.0]),
            np.array([114.0, 140.0, 50.0]),
        ),
        "jungle_emergent": (
            np.array([24.0, 46.0, 24.0]),
            np.array([36.0, 74.0, 33.0]),
            np.array([68.0, 110.0, 42.0]),
            np.array([118.0, 148.0, 50.0]),
        ),
        "swamp_willow": (
            np.array([26.0, 45.0, 28.0]),   # Moody bog-moss interior shadow
            np.array([46.0, 68.0, 33.0]),   # Weeping moss-jade
            np.array([74.0, 98.0, 40.0]),
            np.array([108.0, 126.0, 50.0]),
        ),
        "savanna_acacia": (
            np.array([48.0, 46.0, 26.0]),   # Warm olive-umber interior shadow (never black)
            np.array([74.0, 78.0, 30.0]),   # Dry olive-ochre mid
            np.array([104.0, 108.0, 40.0]),
            np.array([142.0, 136.0, 52.0]), # Sunlit dry savanna olive-gold
        ),
        "broadleaf_warm": (
            np.array([26.0, 46.0, 22.0]),   # Deep warm forest-olive shadow
            np.array([44.0, 76.0, 29.0]),   # Rich woodland broadleaf midtone
            np.array([82.0, 114.0, 38.0]),  # Sun-warmed olive-emerald
            np.array([132.0, 150.0, 50.0]), # Warm sunlit olive-gold NW crest
        ),
    }
    c_deep, c_mid, c_bright, c_sun = [x.astype(np.float32) for x in palettes[style]]

    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    leaf_mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)

    fine_grain = periodic_fbm(size, min_freq=14, max_freq=64, beta=1.50, seed=seed + 17)
    global_nw = np.clip((-(xx - cx) - (yy - cy)) / (size * 0.68) * 0.5 + 0.5, 0.0, 1.0)

    # 1. Gnarled wooden limbs tucked inside boughs (NO pre-leaf backing circles that could poke out!)
    n_arms = 5 if style == "savanna_acacia" else 6
    arm_base = float(rng.uniform(0, 2 * math.pi))
    bough_centers: list[tuple[float, float, float, float]] = []

    for ai in range(n_arms):
        ang = arm_base + ai * (2.0 * math.pi / n_arms) + float(rng.uniform(-0.24, 0.24))
        arm_len = size * float(rng.uniform(0.26, 0.35))
        ts = np.linspace(0.0, 1.0, 48)
        bx_l = cx + np.cos(ang + 0.24 * np.sin(ts * 3.0)) * (ts * arm_len * 0.78)
        by_l = cy + np.sin(ang + 0.24 * np.sin(ts * 3.0)) * (ts * arm_len * 0.78)
        bw_l = (10.5 if style == "savanna_acacia" else 8.5) * (1.0 - ts * 0.78) + 1.5
        dist_l = np.hypot(xx[..., None] - bx_l[None, None, ::2], yy[..., None] - by_l[None, None, ::2])
        bmask = (dist_l / bw_l[None, None, ::2]).min(axis=-1) < 1.0
        b_col = np.array([64.0, 48.0, 32.0], dtype=np.float32) * (0.82 + 0.32 * fine_grain[..., None])
        rgb = np.where(bmask[..., None], b_col, rgb)
        height = np.maximum(height, np.where(bmask, 0.20, 0.0))
        mask |= bmask

        # 3 bough domes along each arm (outer, mid, inner)
        for frac, r_sc, h_b in [(0.88, 0.135, 0.36), (0.56, 0.145, 0.62), (0.26, 0.125, 0.84)]:
            if style == "savanna_acacia" and frac < 0.35:
                frac = float(rng.uniform(0.42, 0.74))
            ja = ang + float(rng.uniform(-0.28, 0.28))
            bcx = cx + math.cos(ja) * (arm_len * frac)
            bcy = cy + math.sin(ja) * (arm_len * frac)
            brad = size * r_sc * float(rng.uniform(0.86, 1.14))
            bough_centers.append((bcx, bcy, brad, h_b))

    # 2. Radiating tropical monstera/palm under-fronds for jungle_emergent
    if style == "jungle_emergent":
        for fi in range(11):
            fang = fi * (2 * math.pi / 11) + float(rng.uniform(-0.18, 0.18))
            flen = float(rng.uniform(size * 0.35, size * 0.44))
            ca, sa = math.cos(fang), math.sin(fang)
            ux = (xx - cx) * ca + (yy - cy) * sa
            uy = -(xx - cx) * sa + (yy - cy) * ca
            t_f = ux / flen
            in_len = (t_f > 0.12) & (t_f < 1.0)
            half_w = flen * 0.16 * np.sin(np.clip(t_f, 0.0, 1.0) * math.pi)
            pinna = 0.76 + 0.24 * np.sqrt(np.clip(0.5 + 0.5 * np.cos(t_f * 22.0), 0.0, 1.0))
            fmask = in_len & (np.abs(uy) < half_w * pinna)
            if fmask.any():
                nw_f = np.clip((-ca - sa) * 0.30 + 0.42, 0.12, 0.75)
                f_col = c_deep + (c_mid - c_deep) * np.clip(nw_f + 0.30 * (fine_grain - 0.45), 0.0, 1.0)[..., None]
                rgb = np.where(fmask[..., None], f_col, rgb)
                height = np.maximum(height, np.where(fmask, 0.24, 0.0))
                fedt = ndimage.distance_transform_edt(fmask).astype(np.float32)
                ink = np.maximum(ink, np.clip(1.4 - fedt, 0.0, 1.0) * fmask * 0.48)
                mask |= fmask
                leaf_mask |= fmask

    # 3. Generate overlapping botanical compound leaf-branchlets grouped around the bough domes!
    branchlets: list[tuple[float, float, float, float, float, float, float, float]] = []
    n_per_bough = 24 if style != "savanna_acacia" else 21
    for bcx, bcy, brad, b_elev in bough_centers:
        for _ in range(n_per_bough):
            # Cluster tighter around distinct bough cushions (`0.86` reach) so deep Prussian-green crevices peek between boughs!
            r_frac = float(np.power(rng.uniform(0.0, 0.86), 0.65))
            loc_a = float(rng.uniform(0.0, 2.0 * math.pi))
            ax_b = 1.22 if style == "savanna_acacia" else (0.86 if style == "swamp_willow" else 1.0)
            ay_b = 0.86 if style == "savanna_acacia" else (1.20 if style == "swamp_willow" else 1.0)
            lx_p = bcx + math.cos(loc_a) * brad * r_frac * ax_b
            ly_p = bcy + math.sin(loc_a) * brad * r_frac * ay_b
            if not (34.0 <= lx_p <= size - 34.0 and 34.0 <= ly_p <= size - 34.0):
                continue
            # Outward growth direction from bough center + organic splay
            grow_ang = math.atan2(ly_p - cy, lx_p - cx) + float(rng.uniform(-0.65, 0.65))
            if style == "swamp_willow":
                # Weeping drooping willow sprays
                grow_ang = 0.55 * grow_ang + 0.45 * (math.pi * 0.5) + float(rng.uniform(-0.35, 0.35))
            blen = float(rng.uniform(24.0, 39.0) * (0.85 if style == "savanna_acacia" else 1.0))
            bwid = blen * (0.36 if style == "swamp_willow" else (0.58 if style == "jungle_emergent" else 0.48))
            dome_h = math.sqrt(max(0.0, 1.0 - min(r_frac, 1.0) ** 2))
            loc_nw_b = float(np.clip((-(lx_p - bcx) - (ly_p - bcy)) / max(brad * 1.35, 1.0) * 0.5 + 0.5, 0.0, 1.0))
            glob_nw_b = float(np.clip((-(lx_p - cx) - (ly_p - cy)) / (size * 0.58) * 0.5 + 0.5, 0.0, 1.0))
            z_sort = 0.50 * b_elev + 0.28 * dome_h + 0.14 * loc_nw_b + float(rng.uniform(-0.08, 0.08))
            # Stronger NW sunlit crest vs SE deep emerald/Prussian shadow contrast!
            light_val = float(
                np.clip(
                    0.06 + 0.24 * b_elev + 0.18 * dome_h + 0.24 * loc_nw_b + 0.28 * glob_nw_b + rng.uniform(-0.08, 0.08),
                    0.02,
                    0.98,
                )
            )
            branchlets.append((z_sort, lx_p, ly_p, grow_ang, blen, bwid, light_val, float(rng.uniform(0.0, 2.0 * math.pi))))

    branchlets.sort(key=lambda item: item[0])

    n_pairs = 4.5 if style == "swamp_willow" else (3.0 if style == "jungle_emergent" else 3.5)
    for z_s, ox, oy, gang, blen, bwid, lval, ph in branchlets:
        pad = int(math.ceil(blen * 0.72)) + 5
        y0, y1 = max(0, int(oy) - pad), min(size, int(oy) + pad + 1)
        x0, x1 = max(0, int(ox) - pad), min(size, int(ox) + pad + 1)
        ca, sa = math.cos(gang), math.sin(gang)
        dx = xx[y0:y1, x0:x1] - ox
        dy = yy[y0:y1, x0:x1] - oy
        u = (dx * ca + dy * sa) / blen + 0.5
        v = (-dx * sa + dy * ca)
        u_swept = u - 0.24 * (np.abs(v) / max(bwid, 1.0))
        in_u = (u > 0.0) & (u < 1.02)
        env = bwid * (np.maximum(np.sin(np.clip(u, 0.0, 1.0) * math.pi), 0.0) ** 0.78)
        lobe = 0.30 + 0.70 * np.sqrt(np.clip(0.5 + 0.5 * np.cos(u_swept * 2.0 * math.pi * n_pairs + ph * 0.2), 0.0, 1.0))
        tip_cap = bwid * 0.42 * np.sqrt(np.clip(1.0 - ((u - 0.86) / 0.16) ** 2, 0.0, 1.0))
        reach = np.maximum(env * lobe, tip_cap) * (0.90 + 0.18 * fine_grain[y0:y1, x0:x1])
        lmask = in_u & (np.abs(v) < reach)
        if not lmask.any():
            continue

        # Cast rich woodland shadow 4px SE inter-leaf occlusion onto underlying branchlets (convex blend, never black!)
        sh_dx = dx - 3.6
        sh_dy = dy - 4.0
        sh_u = (sh_dx * ca + sh_dy * sa) / blen + 0.5
        sh_v = (-sh_dx * sa + sh_dy * ca)
        sh_m = (sh_u > 0.0) & (sh_u < 1.02) & (np.abs(sh_v) < reach * 1.12) & (~lmask) & mask[y0:y1, x0:x1]
        rgb[y0:y1, x0:x1] = np.where(
            sh_m[..., None],
            rgb[y0:y1, x0:x1] * 0.45 + c_deep * 0.55,
            rgb[y0:y1, x0:x1],
        )

        # Leaf shading: darker at stem base & midrib crease, brighter toward sunlit NW-facing tip & upper blade!
        blade_sun = np.clip((-dx - dy) / max(blen * 0.9, 1.0) * 0.36 + 0.50, 0.12, 0.94)
        tip_bright = np.clip(u * 0.90 + 0.14, 0.18, 1.04)
        vein_dip = 1.0 - 0.18 * np.exp(-((v / 1.6) ** 2))
        px_t = np.clip(
            (lval - 0.44) * 1.24
            + 0.46
            + 0.20 * (tip_bright - 0.55)
            + 0.20 * (blade_sun - 0.50)
            + 0.12 * (fine_grain[y0:y1, x0:x1] - 0.5),
            0.0,
            1.0,
        )[..., None] * vein_dip[..., None]

        lcol = np.where(
            px_t < 0.34,
            c_deep + (c_mid - c_deep) * (px_t / 0.34),
            np.where(
                px_t < 0.68,
                c_mid + (c_bright - c_mid) * ((px_t - 0.34) / 0.34),
                c_bright + (c_sun - c_bright) * ((px_t - 0.68) / 0.32),
            ),
        )
        ledt = ndimage.distance_transform_edt(lmask).astype(np.float32)
        rim = (ledt <= 1.35) & lmask
        se_px = np.clip((dx + dy) / max(blen, 1.0) * 0.5 + 0.55, 0.20, 0.90)
        l_ink = rim.astype(np.float32) * (0.20 + 0.32 * se_px)

        rgb[y0:y1, x0:x1] = np.where(lmask[..., None], lcol, rgb[y0:y1, x0:x1])
        lh = 0.26 + 0.58 * np.clip(z_s, 0.0, 1.1) + 0.08 * np.clip(ledt / 4.0, 0.0, 1.0)
        height[y0:y1, x0:x1] = np.where(lmask, lh, height[y0:y1, x0:x1])
        ink[y0:y1, x0:x1] = np.where(lmask, l_ink, ink[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] |= lmask
        leaf_mask[y0:y1, x0:x1] |= lmask

    # Fill ONLY true topological interior holes surrounded by leaves (0% chance of outer chords or backing circles!)
    yy_d, xx_d = np.ogrid[-3:4, -3:4]
    disk3 = (xx_d * xx_d + yy_d * yy_d) <= 9
    filled_leaves = ndimage.binary_fill_holes(ndimage.binary_closing(leaf_mask, structure=disk3))
    interior_fill = ndimage.binary_erosion(filled_leaves, iterations=2) & (~mask)
    if style == "savanna_acacia":
        interior_fill &= np.hypot(xx - cx, yy - cy) > size * 0.10
    fill_col = c_deep * (0.94 + 0.14 * fine_grain[..., None])
    rgb = np.where(interior_fill[..., None], fill_col, rgb)
    height = np.where(interior_fill, 0.24, height)
    mask |= interior_fill

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.18, outer_ink_px=1.4, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.04)


def synth_fractured_sandstone_outcrop(
    seed: int,
    size: int = 448,
    variant: str = "mesa",
    base_grain_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize hand-painted pitted & terraced warm sandstone boulder clusters matching `7b86cebe.jpg`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5

    # Reference palette (`7b86cebe.jpg`): cream-ochre NW rim `#EFE0C2`, `#DFC7A0` lit, `#B4926B` mid, `#614833` fissures & SE shade
    c_rim = np.array([239.0, 224.0, 194.0], dtype=np.float32)
    c_sun = np.array([223.0, 199.0, 160.0], dtype=np.float32)
    c_mid = np.array([176.0, 142.0, 102.0], dtype=np.float32)
    c_shd = np.array([96.0, 70.0, 48.0], dtype=np.float32)
    c_deep = np.array([66.0, 47.0, 32.0], dtype=np.float32)

    warp_lo = warped_fbm(size, seed=seed + 11, min_freq=2, max_freq=9, warp_px=14.0)
    warp_mid = periodic_fbm(size, min_freq=4, max_freq=18, beta=1.70, seed=seed + 23)
    strata = periodic_fbm(
        size, min_freq=6, max_freq=34, beta=1.50, anisotropy=(3.5, 0.75), angle_rad=-0.46, seed=seed + 37
    )
    # Multi-scale pitted sandstone mineral relief (eliminates flat vector polygon fills!)
    pit_med = periodic_fbm(size, min_freq=12, max_freq=54, beta=1.45, seed=seed + 49)
    pit_fine = periodic_fbm(size, min_freq=28, max_freq=124, beta=1.35, seed=seed + 59)
    rock_bump = 0.44 * strata + 0.34 * pit_med + 0.22 * pit_fine
    bgy, bgx = np.gradient(rock_bump)

    if variant == "mesa":
        block_defs = [
            (cx - size * 0.19, cy + size * 0.13, size * 0.20, 1.38, -0.45, 0.44),
            (cx + size * 0.20, cy - size * 0.10, size * 0.19, 1.32, 0.62, 0.48),
            (cx + size * 0.14, cy + size * 0.15, size * 0.22, 1.42, -0.28, 0.60),
            (cx - size * 0.14, cy - size * 0.13, size * 0.24, 1.36, 0.38, 0.74),
            (cx + size * 0.01, cy + size * 0.01, size * 0.29, 1.34, -0.52, 0.94),
        ]
    else:
        block_defs = [
            (cx + size * 0.16, cy + size * 0.13, size * 0.19, 1.36, 0.48, 0.48),
            (cx - size * 0.17, cy + size * 0.08, size * 0.21, 1.42, -0.58, 0.60),
            (cx + size * 0.07, cy - size * 0.13, size * 0.21, 1.30, 0.25, 0.74),
            (cx - size * 0.03, cy - size * 0.01, size * 0.26, 1.38, -0.42, 0.92),
        ]

    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    fissure = np.zeros((size, size), dtype=np.float32)

    grain_lum = None
    if base_grain_rgb is not None:
        g_crop = base_grain_rgb[:size, :size].astype(np.float32)
        g_raw = g_crop.mean(axis=-1) / max(float(g_crop.mean()), 1.0)
        grain_lum = 0.65 * g_raw + 0.35 * ndimage.gaussian_filter(g_raw, sigma=1.2)

    for b_idx, (bx, by, brad, stretch, rot_ang, b_h) in enumerate(block_defs):
        ca_b, sa_b = math.cos(rot_ang), math.sin(rot_ang)
        rx = ((xx - bx) * ca_b + (yy - by) * sa_b) / stretch + (warp_lo - 0.5) * (size * 0.058)
        ry = (-(xx - bx) * sa_b + (yy - by) * ca_b) + (warp_mid - 0.5) * (size * 0.046)
        ang = np.arctan2(ry, rx)
        ph1, ph2, ph3 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        lobe_r = brad * (
            0.88
            + 0.11 * np.cos(2.0 * ang + ph1)
            + 0.09 * np.cos(3.0 * ang + ph2)
            + 0.05 * np.cos(5.0 * ang + ph3)
        )
        d_norm = np.hypot(rx, ry) / np.maximum(lobe_r, 1.0)
        bmask = d_norm < 1.0
        if not bmask.any():
            continue

        # Soft smoky warm-umber inter-block drop shadow cast onto lower blocks to the SE!
        sh_rx = ((xx - (bx + size * 0.036)) * ca_b + (yy - (by + size * 0.030)) * sa_b) / stretch + (warp_lo - 0.5) * (size * 0.058)
        sh_ry = (-(xx - (bx + size * 0.036)) * sa_b + (yy - (by + size * 0.030)) * ca_b) + (warp_mid - 0.5) * (size * 0.046)
        sh_ang = np.arctan2(sh_ry, sh_rx)
        sh_lobe = brad * (0.88 + 0.11 * np.cos(2.0 * sh_ang + ph1) + 0.09 * np.cos(3.0 * sh_ang + ph2) + 0.05 * np.cos(5.0 * sh_ang + ph3))
        sh_dist = np.hypot(sh_rx, sh_ry) / np.maximum(sh_lobe, 1.0)
        cast_ao = np.clip((1.10 - sh_dist) / 0.14, 0.0, 1.0) * (~bmask) * mask
        rgb = rgb * (1.0 - 0.52 * cast_ao[..., None]) + c_deep * (0.52 * cast_ao[..., None])

        bedt = ndimage.distance_transform_edt(bmask).astype(np.float32)
        gy_d, gx_d = np.gradient(ndimage.gaussian_filter(d_norm, sigma=1.8))
        gnorm = np.hypot(gx_d, gy_d) + 1e-6
        out_nx, out_ny = gx_d / gnorm, gy_d / gnorm
        se_wall = np.clip((out_nx * 0.72 + out_ny * 0.69) * 0.58 + 0.45, 0.0, 1.0)
        nw_wall = 1.0 - se_wall

        n_cells = 12 if b_idx == len(block_defs) - 1 else 9
        cell_pts = []
        for _ in range(n_cells):
            cpx = bx + float(rng.uniform(-0.85, 0.85)) * brad * stretch
            cpy = by + float(rng.uniform(-0.85, 0.85)) * brad
            tilt_nx = float(rng.uniform(-0.46, 0.34))
            tilt_ny = float(rng.uniform(-0.46, 0.34))
            tone_jit = float(rng.uniform(-0.06, 0.07))
            cell_pts.append((cpx, cpy, tilt_nx, tilt_ny, tone_jit))

        wx_f = xx + (warp_lo - 0.5) * 18.0 + (warp_mid - 0.5) * 8.0
        wy_f = yy + (warp_mid - 0.5) * 18.0 - (warp_lo - 0.5) * 8.0
        ca_s, sa_s = math.cos(-0.46), math.sin(-0.46)
        cdists = np.stack(
            [
                np.hypot(
                    ((wx_f - p[0]) * ca_s + (wy_f - p[1]) * sa_s) / 1.65,
                    -(wx_f - p[0]) * sa_s + (wy_f - p[1]) * ca_s,
                )
                for p in cell_pts
            ],
            axis=-1,
        )
        order = np.argsort(cdists, axis=-1)
        idx1 = order[..., 0]
        d1 = np.take_along_axis(cdists, order[..., 0:1], axis=-1)[..., 0]
        d2 = np.take_along_axis(cdists, order[..., 1:2], axis=-1)[..., 0]
        joint_gap = d2 - d1

        # Softly blend planar facet tilts across joints so facets read as weathered painted stone, NEVER flat vector polygons!
        fnx = ndimage.gaussian_filter(np.take(np.array([p[2] for p in cell_pts], dtype=np.float32), idx1), sigma=1.6)
        fny = ndimage.gaussian_filter(np.take(np.array([p[3] for p in cell_pts], dtype=np.float32), idx1), sigma=1.6)
        fjit = ndimage.gaussian_filter(np.take(np.array([p[4] for p in cell_pts], dtype=np.float32), idx1), sigma=1.6)

        # Subtle stepped sandstone cap terrace inside each block + micro-relief surface normals!
        cap_mask = (d_norm < 0.64 + 0.10 * (strata - 0.5)) & (bedt > 12.0)
        cap_edt = ndimage.distance_transform_edt(cap_mask).astype(np.float32)
        cap_step_ao = np.exp(-0.5 * ((d_norm - (0.66 + 0.10 * (strata - 0.5))) / 0.055) ** 2) * se_wall * 0.36
        cap_lip_hi = np.exp(-0.5 * ((cap_edt - 2.2) / 1.6) ** 2) * nw_wall * 0.45

        bevel_w = 6.0 + 20.0 * se_wall + 3.5 * (warp_lo - 0.5)
        bevel_t = np.clip(bedt / np.maximum(bevel_w, 1.0), 0.0, 1.0)
        bevel_smooth = bevel_t * bevel_t * (3.0 - 2.0 * bevel_t)
        boulder_nw = np.clip((-(xx - bx) * 0.70 - (yy - by) * 0.70) / max(brad * 1.25, 1.0) * 0.38, -0.28, 0.28)
        dome_roll = np.clip(d1 / max(brad * 0.45, 1.0), 0.0, 1.0) * 0.08

        nx = out_nx * (1.0 - bevel_smooth) * 0.92 + fnx * bevel_smooth - bgx * 2.8
        ny = out_ny * (1.0 - bevel_smooth) * 0.92 + fny * bevel_smooth - bgy * 2.8
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.06, 1.0))
        sun_dot = np.clip(-0.62 * nx - 0.60 * ny + 0.50 * nz, 0.0, 1.0)

        light_t = np.clip(
            (sun_dot - 0.14) / 0.76
            + boulder_nw
            - dome_roll
            - cap_step_ao
            + fjit
            + 0.16 * (strata - 0.5)
            + 0.13 * (pit_med - 0.5)
            + 0.08 * (pit_fine - 0.5)
            + 0.06 * (b_h - 0.65),
            0.0,
            1.0,
        )[..., None]

        bcol = np.where(
            light_t < 0.46,
            c_shd + (c_mid - c_shd) * (light_t / 0.46),
            c_mid + (c_sun - c_mid) * ((light_t - 0.46) / 0.54),
        )
        if grain_lum is not None:
            bcol *= (0.76 + 0.24 * grain_lum)[..., None]

        # Pitted mineral speckles + warm sunlit cream rim-lighting on NW facet & boulder edges!
        speck_dark = np.clip((0.24 - pit_fine) * 2.4, 0.0, 0.22)[..., None]
        speck_lit = np.clip((pit_fine - 0.78) * 2.2, 0.0, 0.18)[..., None] * nw_wall[..., None]
        bcol = bcol * (1.0 - speck_dark) + c_rim * speck_lit

        chisel_lip = (
            np.exp(-0.5 * ((bedt - bevel_w * 0.85) / 2.2) ** 2) * np.power(nw_wall, 1.3) * (0.65 + 0.55 * pit_med)
            + cap_lip_hi * (0.70 + 0.40 * pit_med)
        )
        # Wide smoky AO trough (`sigma=6.2 px`) + crisp core fissure (`sigma=1.4 px`) along every fracture!
        joint_ao = np.exp(-0.5 * (joint_gap / 6.2) ** 2) * np.clip((bedt - 2.0) / 5.0, 0.0, 1.0) * (0.65 + 0.45 * pit_med)
        joint_core = np.exp(-0.5 * (joint_gap / 1.45) ** 2) * np.clip((bedt - 2.5) / 4.0, 0.0, 1.0)
        joint_hi = (
            np.exp(-0.5 * ((joint_gap - 2.8) / 1.8) ** 2)
            * np.clip((-fnx - fny) * 0.8 + 0.42, 0.0, 1.0)
            * np.clip((bedt - 4.0) / 4.0, 0.0, 1.0)
            * (0.65 + 0.50 * pit_med)
        )

        rim_w = np.clip(chisel_lip * 0.48 + joint_hi * 0.34, 0.0, 0.65)[..., None]
        bcol = bcol * (1.0 - rim_w) + c_rim * rim_w
        ao_w = np.clip(0.36 * joint_ao + 0.56 * joint_core, 0.0, 0.78)[..., None]
        bcol = bcol * (1.0 - ao_w) + c_shd * 0.85 * ao_w

        # Soft smoky AO at overlapping block base
        seam_ao = np.clip((7.0 - bedt) / 7.0, 0.0, 1.0) * bmask * mask * 0.42
        bcol = bcol * (1.0 - seam_ao[..., None]) + c_deep * seam_ao[..., None]
        seam_fiss = np.clip(2.0 - bedt, 0.0, 1.0) * bmask * mask * 0.72
        rgb = np.where(bmask[..., None], bcol, rgb)
        fissure = np.where(bmask, np.maximum(fissure * 0.18, np.maximum(seam_fiss, joint_core * 0.38)), fissure)
        mask |= bmask

    mask = keep_largest_components(ndimage.binary_closing(mask, iterations=1), max_count=1, min_area=300)
    edt_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    edt_out = ndimage.distance_transform_edt(~mask).astype(np.float32)
    alpha = np.clip(edt_in - edt_out + 0.65, 0.0, 1.0)

    # Warm burnt-umber outer contour ONLY on shaded SE/flank rim; light warm ochre on sunlit NW rim!
    gy_h, gx_h = np.gradient(ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.8))
    se_outer = np.clip((-gx_h - gy_h) * 2.2 + 0.40, 0.0, 1.0)
    outer_w = 1.1 + 1.3 * se_outer
    outer_rim = np.clip(outer_w - edt_in + 0.45, 0.0, 1.0) * (alpha > 0.05)
    rim_mix = np.maximum(outer_rim * (0.18 + 0.58 * se_outer), fissure * 0.68)[..., None]
    rgb = rgb * (1.0 - rim_mix) + c_deep * rim_mix

    rgba = np.concatenate([np.clip(rgb, 0.0, 255.0), (alpha * 255.0)[..., None]], axis=-1).astype(np.uint8)
    return trim_and_fit_rgba(decontaminate_rgba(rgba, alpha_cutoff=8), max_dim=size, pad_frac=0.04)


def synth_snow_mantled_crag(
    seed: int,
    size: int = 448,
    cluster: bool = False,
    base_grain_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize wind-brushed pillowy snow mantles draped over coarse blue-slate granite crags (`21540001.jpg`)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5

    c_slate_deep = np.array([38.0, 46.0, 60.0], dtype=np.float32)   # `#262E3C`
    c_slate_mid = np.array([72.0, 84.0, 102.0], dtype=np.float32)   # `#485466`
    c_slate_lit = np.array([114.0, 128.0, 148.0], dtype=np.float32)
    c_snow_lip = np.array([154.0, 184.0, 214.0], dtype=np.float32)

    warp_lo = warped_fbm(size, seed=seed + 17, min_freq=2, max_freq=9, warp_px=15.0)
    warp_mid = periodic_fbm(size, min_freq=4, max_freq=18, beta=1.70, seed=seed + 29)
    cleavage = periodic_fbm(
        size, min_freq=7, max_freq=38, beta=1.45, anisotropy=(3.2, 0.76), angle_rad=-0.58, seed=seed + 43
    )
    # Coarse granite rock-grain brushwork + wind-brushed snow ripple relief!
    granite_med = periodic_fbm(size, min_freq=14, max_freq=64, beta=1.40, seed=seed + 53)
    granite_fine = periodic_fbm(size, min_freq=30, max_freq=132, beta=1.30, seed=seed + 61)
    rock_bump = 0.42 * cleavage + 0.36 * granite_med + 0.22 * granite_fine
    rgy, rgx = np.gradient(rock_bump)
    wind_snow_tex = periodic_fbm(
        size, min_freq=6, max_freq=26, beta=1.55, anisotropy=(3.4, 0.80), angle_rad=0.68, seed=seed + 73
    )

    if cluster:
        block_defs = [
            (cx + size * 0.17, cy + size * 0.14, size * 0.19, 1.35, 0.42, 0.52),
            (cx - size * 0.18, cy + size * 0.10, size * 0.21, 1.40, -0.52, 0.64),
            (cx + size * 0.13, cy - size * 0.12, size * 0.22, 1.32, 0.28, 0.78),
            (cx - size * 0.09, cy - size * 0.08, size * 0.26, 1.36, -0.38, 0.94),
        ]
    else:
        block_defs = [
            (cx + size * 0.18, cy + size * 0.12, size * 0.20, 1.34, 0.50, 0.50),
            (cx - size * 0.16, cy + size * 0.13, size * 0.21, 1.42, -0.44, 0.62),
            (cx + size * 0.04, cy + size * 0.03, size * 0.30, 1.36, -0.32, 0.84),
            (cx - size * 0.07, cy - size * 0.07, size * 0.24, 1.32, 0.36, 0.96),
        ]

    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    snow_union = np.zeros((size, size), dtype=bool)

    grain_lum = None
    if base_grain_rgb is not None:
        g_crop = base_grain_rgb[:size, :size].astype(np.float32)
        g_raw = g_crop.mean(axis=-1) / max(float(g_crop.mean()), 1.0)
        grain_lum = 0.68 * g_raw + 0.32 * ndimage.gaussian_filter(g_raw, sigma=1.1)

    for b_idx, (bx, by, brad, stretch, rot_ang, b_h) in enumerate(block_defs):
        ca_b, sa_b = math.cos(rot_ang), math.sin(rot_ang)
        rx = ((xx - bx) * ca_b + (yy - by) * sa_b) / stretch + (warp_lo - 0.5) * (size * 0.056)
        ry = (-(xx - bx) * sa_b + (yy - by) * ca_b) + (warp_mid - 0.5) * (size * 0.044)
        ang = np.arctan2(ry, rx)
        ph1, ph2, ph3 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        lobe_r = brad * (0.88 + 0.11 * np.cos(2.0 * ang + ph1) + 0.09 * np.cos(3.0 * ang + ph2) + 0.05 * np.cos(5.0 * ang + ph3))
        d_norm = np.hypot(rx, ry) / np.maximum(lobe_r, 1.0)
        bmask = d_norm < 1.0
        if not bmask.any():
            continue

        sh_rx = ((xx - (bx + size * 0.032)) * ca_b + (yy - (by + size * 0.026)) * sa_b) / stretch + (warp_lo - 0.5) * (size * 0.056)
        sh_ry = (-(xx - (bx + size * 0.032)) * sa_b + (yy - (by + size * 0.026)) * ca_b) + (warp_mid - 0.5) * (size * 0.044)
        sh_ang = np.arctan2(sh_ry, sh_rx)
        sh_lobe = brad * (0.88 + 0.11 * np.cos(2.0 * sh_ang + ph1) + 0.09 * np.cos(3.0 * sh_ang + ph2) + 0.05 * np.cos(5.0 * sh_ang + ph3))
        sh_dist = np.hypot(sh_rx, sh_ry) / np.maximum(sh_lobe, 1.0)
        cast_ao = np.clip((1.08 - sh_dist) / 0.12, 0.0, 1.0) * (~bmask) * mask
        rgb = rgb * (1.0 - 0.50 * cast_ao[..., None]) + c_slate_deep * (0.50 * cast_ao[..., None])

        bedt = ndimage.distance_transform_edt(bmask).astype(np.float32)
        gy_d, gx_d = np.gradient(ndimage.gaussian_filter(d_norm, sigma=1.6))
        gnorm = np.hypot(gx_d, gy_d) + 1e-6
        out_nx, out_ny = gx_d / gnorm, gy_d / gnorm
        se_wall = np.clip((out_nx * 0.72 + out_ny * 0.69) * 0.58 + 0.45, 0.0, 1.0)

        n_cells = 9
        cell_pts = []
        for _ in range(n_cells):
            cell_pts.append(
                (
                    bx + float(rng.uniform(-0.85, 0.85)) * brad * stretch,
                    by + float(rng.uniform(-0.85, 0.85)) * brad,
                    float(rng.uniform(-0.44, 0.38)),
                    float(rng.uniform(-0.44, 0.38)),
                    float(rng.uniform(-0.07, 0.08)),
                )
            )
        wx_f = xx + (warp_lo - 0.5) * 15.0
        wy_f = yy + (warp_mid - 0.5) * 15.0
        ca_s, sa_s = math.cos(-0.54), math.sin(-0.54)
        cdists = np.stack(
            [
                np.hypot(
                    ((wx_f - p[0]) * ca_s + (wy_f - p[1]) * sa_s) / 1.60,
                    -(wx_f - p[0]) * sa_s + (wy_f - p[1]) * ca_s,
                )
                for p in cell_pts
            ],
            axis=-1,
        )
        order = np.argsort(cdists, axis=-1)
        idx1 = order[..., 0]
        joint_gap = (
            np.take_along_axis(cdists, order[..., 1:2], axis=-1)[..., 0]
            - np.take_along_axis(cdists, order[..., 0:1], axis=-1)[..., 0]
        )
        fnx = ndimage.gaussian_filter(np.take(np.array([p[2] for p in cell_pts], dtype=np.float32), idx1), sigma=1.5)
        fny = ndimage.gaussian_filter(np.take(np.array([p[3] for p in cell_pts], dtype=np.float32), idx1), sigma=1.5)
        fjit = ndimage.gaussian_filter(np.take(np.array([p[4] for p in cell_pts], dtype=np.float32), idx1), sigma=1.5)

        bevel_w = 5.5 + 17.0 * se_wall + 2.5 * (warp_lo - 0.5)
        bevel_t = np.clip(bedt / np.maximum(bevel_w, 1.0), 0.0, 1.0)
        bevel_s = bevel_t * bevel_t * (3.0 - 2.0 * bevel_t)
        nx = out_nx * (1.0 - bevel_s) * 0.90 + fnx * bevel_s - rgx * 3.0
        ny = out_ny * (1.0 - bevel_s) * 0.90 + fny * bevel_s - rgy * 3.0
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.08, 1.0))
        sun_dot = np.clip(-0.62 * nx - 0.60 * ny + 0.52 * nz, 0.0, 1.0)

        rock_t = np.clip(
            (sun_dot - 0.14) / 0.78
            + fjit
            + 0.16 * (cleavage - 0.5)
            + 0.15 * (granite_med - 0.5)
            + 0.10 * (granite_fine - 0.5),
            0.0,
            1.0,
        )[..., None]
        rcol = np.where(
            rock_t < 0.48,
            c_slate_deep + (c_slate_mid - c_slate_deep) * (rock_t / 0.48),
            c_slate_mid + (c_slate_lit - c_slate_mid) * ((rock_t - 0.48) / 0.52),
        )
        if grain_lum is not None:
            rcol *= (0.72 + 0.28 * grain_lum)[..., None]

        # Coarse granite mineral flecks + smoky fissure AO on exposed blue-slate crags
        fleck_hi = np.clip((granite_fine - 0.76) * 2.4, 0.0, 0.22)[..., None] * (1.0 - se_wall[..., None] * 0.6)
        rcol = rcol * (1.0 - fleck_hi) + np.array([148.0, 162.0, 180.0], dtype=np.float32) * fleck_hi
        joint_ao = np.exp(-0.5 * (joint_gap / 5.0) ** 2) * np.clip((bedt - 2.0) / 4.0, 0.0, 1.0) * 0.36
        joint_line = np.exp(-0.5 * (joint_gap / 1.35) ** 2) * np.clip((bedt - 2.5) / 4.0, 0.0, 1.0) * 0.58
        seam_line = np.clip(2.0 - bedt, 0.0, 1.0) * bmask * mask * 0.75
        crev = np.clip(joint_ao + np.maximum(joint_line, seam_line), 0.0, 0.82)[..., None]
        rcol = rcol * (1.0 - crev) + (c_slate_deep * 0.65) * crev

        rgb = np.where(bmask[..., None], rcol, rgb)
        mask |= bmask

        # Snow mantle reaches ALL THE WAY (`min_edge = 0`) to the sunlit NW silhouette edge so NO dark charcoal ring wraps the snow!
        # Steep SE cliff faces (`se_wall > 0.42`) stay bare rugged blue-slate crag ledges (`min_edge` up to `24 px`)!
        local_nw = np.clip((-(xx - bx) * 0.72 - (yy - by) * 0.69) / max(brad * 1.15, 1.0) * 0.56 + 0.52, 0.0, 1.0)
        snow_pref = 0.56 * local_nw + 0.32 * warp_lo + 0.12 * b_h
        min_edge = 24.0 * np.power(np.clip((se_wall - 0.36) / 0.64, 0.0, 1.0), 1.45)
        b_snow = bmask & (bedt >= min_edge) & (snow_pref > 0.50)
        snow_union |= b_snow

    mask = keep_largest_components(ndimage.binary_closing(mask, iterations=1), max_count=1, min_area=300)
    # Dilate snow slightly past NW silhouette before intersecting with `mask` so NW snow rim has 100% snow coverage (`sedt` high at NW edge!)
    nw_half = ((xx - cx) * 0.70 + (yy - cy) * 0.70) < (size * 0.08)
    snow_raw = ndimage.binary_closing(snow_union, iterations=4)
    snow_Clean_inner = ndimage.binary_fill_holes(ndimage.binary_opening(snow_raw, iterations=2))
    snow_mask = keep_largest_components(snow_Clean_inner & mask, max_count=2, min_area=200)

    # Cast soft cool glacier-slate shadow from overhanging snow pillow onto exposed SE rock ledges right below it
    snow_overhang_soft = ndimage.gaussian_filter(
        ndimage.shift(snow_mask.astype(np.float32), shift=(6.5, 5.5), order=1),
        sigma=2.4,
    ) * mask * (~snow_mask)
    rgb = rgb * (1.0 - 0.48 * snow_overhang_soft[..., None]) + c_slate_deep * (0.48 * snow_overhang_soft[..., None])

    # Wind-brushed 3D pillowy snow relief: compute distance to ONLY the interior rock-facing snow edge (NOT the outer NW sprite boundary!)
    # so the NW snow margin stays luminous `#F4F9FE` all the way to the feathered alpha edge with ZERO dark ring!
    interior_rock = mask & (~snow_mask)
    dist_to_rock = ndimage.distance_transform_edt(~interior_rock).astype(np.float32)
    drift_wave = periodic_fbm(
        size, min_freq=3, max_freq=10, beta=1.70, anisotropy=(2.8, 0.82), angle_rad=0.72, seed=seed + 91
    )
    snow_dome = (
        ndimage.gaussian_filter(np.clip(dist_to_rock / 22.0, 0.0, 1.0), sigma=4.2)
        + 0.22 * (drift_wave - 0.5)
        + 0.16 * (wind_snow_tex - 0.5)
        + 0.12 * (warp_lo - 0.5)
    )
    sgy, sgx = np.gradient(snow_dome)
    snx, sny = -sgx * 13.5, -sgy * 13.5
    snz = np.ones_like(snow_dome)
    snorm = np.sqrt(snx * snx + sny * sny + snz * snz) + 1e-6
    snx, sny, snz = snx / snorm, sny / snorm, snz / snorm
    global_nw = np.clip((-(xx - cx) * 0.70 - (yy - cy) * 0.70) / (size * 0.40) * 0.5 + 0.5, 0.0, 1.0)
    snow_lit = np.clip(
        0.60 * (-0.64 * snx - 0.62 * sny + 0.45 * snz)
        + 0.28 * global_nw
        + 0.18 * (drift_wave - 0.48)
        + 0.10 * (wind_snow_tex - 0.5),
        0.0,
        1.0,
    )[..., None]

    c_snow_shd_rich = np.array([168.0, 198.0, 228.0], dtype=np.float32)
    c_snow_sun_rich = np.array([248.0, 251.0, 255.0], dtype=np.float32)
    scol = c_snow_shd_rich + (c_snow_sun_rich - c_snow_shd_rich) * np.power(snow_lit, 0.84)

    # Cool glacier-blue overhang lip ONLY where snow meets exposed interior SE slate rock (`dist_to_rock < 6.0 px`)
    lip_w = np.clip((6.0 - dist_to_rock) / 6.0, 0.0, 1.0) * snow_mask
    scol = scol * (1.0 - 0.58 * lip_w[..., None]) + c_snow_lip * (0.58 * lip_w[..., None])

    s_blend = np.where(snow_mask, np.clip(dist_to_rock / 2.2, 0.0, 1.0), 0.0)[..., None]
    # Where there is no adjacent interior rock (along the NW outer boundary of the snow cap), `s_blend` is 1.0!
    rgb = rgb * (1.0 - s_blend) + scol * s_blend

    edt_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    edt_out = ndimage.distance_transform_edt(~mask).astype(np.float32)
    # Slightly softer 1.6px feather along snow-covered NW edge, crisp 1.0px AA along bare rock edge
    on_nw_snow_edge = ndimage.binary_dilation(snow_mask, iterations=3) & nw_half
    alpha_raw = np.where(on_nw_snow_edge, np.clip((edt_in - edt_out + 0.9) / 1.7, 0.0, 1.0), np.clip(edt_in - edt_out + 0.65, 0.0, 1.0))

    # Dark slate silhouette contour ONLY on bare rock rims (`1.0 - s_blend`), ZERO dark outline on the snow-covered rim!
    gy_m, gx_m = np.gradient(ndimage.gaussian_filter(mask.astype(np.float32), sigma=1.8))
    se_outer = np.clip((-gx_m - gy_m) * 2.2 + 0.45, 0.15, 1.0)
    outer_w = 1.3 + 1.1 * se_outer
    outer_rim = np.clip(outer_w - edt_in + 0.45, 0.0, 1.0) * (alpha_raw > 0.05)
    snow_cover_dil = ndimage.gaussian_filter(snow_mask.astype(np.float32), sigma=1.5)
    bare_rock_weight = np.clip(1.0 - snow_cover_dil * 1.35, 0.0, 1.0)
    rmix = (outer_rim * 0.72 * bare_rock_weight)[..., None]
    rgb = rgb * (1.0 - rmix) + np.array([28.0, 35.0, 46.0], dtype=np.float32) * rmix

    rgba = np.concatenate([np.clip(rgb, 0.0, 255.0), (alpha_raw * 255.0)[..., None]], axis=-1).astype(np.uint8)
    return trim_and_fit_rgba(decontaminate_rgba(rgba, alpha_cutoff=6), max_dim=size, pad_frac=0.04)


def synth_stepped_boulder(
    seed: int,
    style: str = "slate_mossy",
    size: int = 480,
    n_steps: int = 5,
    base_grain_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize chiseled 3D cliff-riser & mineral-slab battlemap crag with 1-3 cohesive moss cushions."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5

    palettes = {
        "slate_mossy": (np.array([34.0, 37.0, 36.0]), np.array([104.0, 108.0, 102.0]), np.array([162.0, 162.0, 152.0])),
        "forest_mossy": (np.array([32.0, 36.0, 31.0]), np.array([98.0, 102.0, 90.0]), np.array([154.0, 156.0, 142.0])),
        "sandstone": (np.array([62.0, 34.0, 22.0]), np.array([156.0, 96.0, 58.0]), np.array([214.0, 152.0, 96.0])),
        "sandstone_crag": (np.array([58.0, 34.0, 22.0]), np.array([148.0, 92.0, 56.0]), np.array([202.0, 144.0, 90.0])),
        "snow_crag": (np.array([36.0, 42.0, 48.0]), np.array([96.0, 104.0, 112.0]), np.array([148.0, 156.0, 164.0])),
        "coastal_wet": (np.array([24.0, 29.0, 32.0]), np.array([74.0, 82.0, 86.0]), np.array([128.0, 134.0, 132.0])),
    }
    c_riser, c_mid, c_slab = [x.astype(np.float32) for x in palettes[style]]

    warp = warped_fbm(size, seed=seed + 31, min_freq=3, max_freq=32, warp_px=18.0)
    fine = periodic_fbm(size, min_freq=12, max_freq=116, beta=1.45, seed=seed + 53)
    cleavage = periodic_fbm(size, min_freq=10, max_freq=78, beta=1.40, anisotropy=(3.4, 0.7), angle_rad=-0.65, seed=seed + 67)

    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)

    # Bias cliff wall toward SE / E so dark chiseled cliff risers face SE while stepped ledges face NW!
    cliff_ang = rng.uniform(-0.35, 1.15)  # predominantly E / SE / NE cliff wall like reference!
    flank1_ang = cliff_ang + rng.uniform(1.90, 2.45)
    flank2_ang = cliff_ang - rng.uniform(1.80, 2.35)
    blocks = [
        (cx - math.cos(cliff_ang) * size * 0.04, cy - math.sin(cliff_ang) * size * 0.04, size * 0.36, n_steps, size * 0.095, 0.94),
        (cx + math.cos(flank1_ang) * size * 0.18, cy + math.sin(flank1_ang) * size * 0.17, size * 0.21, max(2, n_steps - 2), size * 0.050, 0.64),
        (cx + math.cos(flank2_ang) * size * 0.16, cy + math.sin(flank2_ang) * size * 0.16, size * 0.16, 2, size * 0.040, 0.48),
    ]

    for b_i, (bcx, bcy, b_rad, b_steps, b_drift, b_max_h) in enumerate(blocks):
        n_facets = int(rng.integers(6, 9))
        facet_angs = np.linspace(0, 2 * math.pi, n_facets, endpoint=False) + rng.uniform(-0.22, 0.22, size=n_facets)
        facet_r_mult = rng.uniform(0.82, 1.12, size=n_facets)
        aspect_x = rng.uniform(0.82, 1.16)
        aspect_y = rng.uniform(0.78, 1.12)
        d_ang = cliff_ang + b_i * 0.85
        # Drift upper terraces slightly toward NW so SE wall stacks into a steep multi-tiered dark cliff riser,
        # OR toward `d_ang` while carving wide chiseled cliff risers on every SE-facing edge!
        drift_vx = -math.cos(d_ang) * b_drift * 0.65
        drift_vy = -math.sin(d_ang) * b_drift * 0.65

        for s in range(b_steps):
            frac = s / max(b_steps - 1, 1)
            scx = bcx + drift_vx * frac
            scy = bcy + drift_vy * frac
            rad = b_rad * (1.0 - 0.46 * frac)
            step_wobble = periodic_fbm(size, 3, 20, seed=seed + 70 + b_i * 11 + s)
            dx = (xx - scx) / aspect_x + (warp - 0.5) * 30.0
            dy = (yy - scy) / aspect_y + (step_wobble - 0.5) * 26.0

            poly_d = np.zeros_like(xx)
            for fa, fm in zip(facet_angs, facet_r_mult):
                proj = dx * math.cos(fa) + dy * math.sin(fa)
                poly_d = np.maximum(poly_d, proj / max(rad * fm, 1.0))

            radial_d = np.hypot(dx, dy) / max(rad, 1.0)
            d_norm = 0.82 * poly_d + 0.18 * radial_d
            smask = d_norm < 1.0
            if not smask.any():
                continue

            step_h = 0.18 + (b_max_h - 0.18) * frac + 0.04 * fine
            take = smask & (step_h >= height - 0.02)
            if not take.any():
                continue

            # Outward cliff normal of this terrace polygon
            gy_d, gx_d = np.gradient(ndimage.gaussian_filter(d_norm, sigma=1.4))
            gnorm = np.hypot(gx_d, gy_d) + 1e-6
            cnx, cny = gx_d / gnorm, gy_d / gnorm
            se_facing = np.clip((cnx * 0.707 + cny * 0.707) * 0.55 + 0.45, 0.0, 1.0)
            nw_facing = 1.0 - se_facing

            sedt = ndimage.distance_transform_edt(smask).astype(np.float32)
            # Chiseled bevel / cliff riser along outer perimeter of EVERY terrace!
            # Wider steep dark cliff wall on SE side (`14..22 px`), narrower crisp step ledge on NW side (`5..8 px`)
            riser_w = 5.5 + 14.5 * se_facing + 3.5 * (warp - 0.5)
            on_riser = sedt < riser_w
            riser_t = np.clip(sedt / np.maximum(riser_w, 1.0), 0.0, 1.0)

            # Cast deep shadow apron onto lower terrace at foot of SE cliff riser
            ao_band = (d_norm >= 1.0) & (d_norm < 1.09 + 0.06 * se_facing) & mask & (height < step_h)
            rgb = np.where(ao_band[..., None], rgb * (0.62 - 0.16 * se_facing[..., None]), rgb)

            # Top slab mineral color (`lum ~ 0.46..0.63` on top plateau, mottled with real rock grain!)
            slab_tone = np.clip(0.32 + 0.44 * frac + 0.18 * nw_facing + 0.24 * (fine - 0.45), 0.0, 1.0)[..., None]
            slab_col = c_mid + (c_slab - c_mid) * slab_tone
            if base_grain_rgb is not None:
                g_crop = base_grain_rgb[:size, :size].astype(np.float32)
                g_lum = g_crop.mean(axis=-1, keepdims=True) / max(float(g_crop.mean()), 1.0)
                slab_col = np.clip(slab_col * (0.70 + 0.30 * g_lum), 0.0, 255.0)

            # Steep cliff riser color: deep charcoal/umber on SE (`c_riser`), raking mid-stone on NW (`0.78 * c_mid`)
            riser_lit = c_riser * (0.78 + 0.48 * cleavage[..., None]) * se_facing[..., None] + (
                c_mid * (0.74 + 0.28 * cleavage[..., None]) * nw_facing[..., None]
            )
            # Crisp pale chisel lip right where top slab meets cliff riser (`riser_t ~ 1.0`)!
            lip_band = np.exp(-0.5 * ((sedt - riser_w) / 1.6) ** 2) * (0.35 + 0.65 * nw_facing)
            scol = np.where(on_riser[..., None], riser_lit + (slab_col - riser_lit) * np.power(riser_t, 2.4)[..., None], slab_col)
            scol += lip_band[..., None] * 28.0

            terrace_h = np.where(on_riser, np.maximum(0.08, step_h - 0.16 * (1.0 - riser_t)), step_h)

            # Crisp ink along foot of terrace step AND along internal slab edge + rock cleavage striations
            foot_ink = np.clip(2.1 - sedt, 0.0, 1.0) * take * mask * 0.85
            crest_ink = np.exp(-0.5 * ((sedt - riser_w) / 1.1) ** 2) * take * (0.32 + 0.42 * se_facing)
            striation_ink = np.clip((0.20 - cleavage) * 3.8, 0.0, 0.55) * on_riser * se_facing
            step_ink = np.maximum(np.maximum(foot_ink if (s > 0 or b_i > 0) else 0.0, crest_ink), striation_ink)

            rgb = np.where(take[..., None], scol, rgb)
            height = np.where(take, terrace_h, height)
            ink = np.where(take, np.maximum(ink * 0.28, step_ink), ink)
            mask |= smask

    # Angular fracture cracks across stone slabs
    crack1 = np.abs(warped_fbm(size, seed=seed + 211, min_freq=3, max_freq=14, warp_px=24.0) - 0.5)
    crack_ink = np.clip((0.014 - crack1) * 55.0, 0.0, 0.66) * mask
    ink = np.maximum(ink, crack_ink)

    # Biome surface treatments: 1-3 large cohesive moss cushions (ZERO polka-dots!), windward snow, or wet basalt
    medt_all = ndimage.distance_transform_edt(mask).astype(np.float32)
    if style in ("slate_mossy", "forest_mossy"):
        # Position 2-3 large lush bumpy moss cushions hugging terrace crevices (matching reference boulder!)
        m_macro = warped_fbm(size, seed=seed + 303, min_freq=2, max_freq=7, warp_px=20.0)
        m_detail = warped_fbm(size, seed=seed + 307, min_freq=5, max_freq=18, warp_px=10.0)
        # Prefer one flank/crevice band rather than top center plateau
        crevice_pref = np.clip(1.0 - np.abs(height - 0.62) * 2.2, 0.2, 1.0)
        thresh = 0.64 if style == "slate_mossy" else 0.58
        moss_raw = mask & (medt_all > 4.0) & ((0.68 * m_macro + 0.20 * m_detail + 0.12 * crevice_pref) > thresh)
        moss_clean = ndimage.binary_opening(ndimage.binary_closing(moss_raw, iterations=3), iterations=2)
        moss = keep_largest_components(moss_clean, max_count=2 if style == "slate_mossy" else 3, min_area=320)
        # Cast dark SE shadow from moss cushion onto stone slab
        moss_sh = ndimage.shift(moss.astype(np.float32), shift=(5.0, 4.5), order=1) > 0.3
        rgb = np.where((moss_sh & mask & (~moss))[..., None], rgb * 0.64, rgb)
        synth_moss_overlay(rgb, height, ink, moss, seed=seed + 309, palette="woodland")
    elif style == "snow_crag":
        s_noise = warped_fbm(size, seed=seed + 401, min_freq=2, max_freq=12, warp_px=18.0)
        nw_wind = np.clip((-(xx - cx) * 0.75 - (yy - cy) * 0.65) / (size * 0.42) * 0.5 + 0.5, 0.0, 1.0)
        snow_score = 0.50 * s_noise + 0.36 * nw_wind + 0.14 * height
        snow_raw = mask & (medt_all > 7.0) & (snow_score > 0.56)
        snow_mask = keep_largest_components(
            ndimage.binary_opening(ndimage.binary_closing(snow_raw, iterations=3), iterations=1),
            max_count=3,
            min_area=260,
        )
        sedt = ndimage.distance_transform_edt(snow_mask).astype(np.float32)
        s_blend = np.clip(sedt / 3.5, 0.0, 1.0)[..., None]
        # Cool glacier-blue shadow on SE drift edge, crisp sunlit snow on NW crest
        snow_col = (
            np.array([178.0, 198.0, 222.0], dtype=np.float32)
            + nw_wind[..., None] * np.array([64.0, 52.0, 32.0])
            + (fine[..., None] - 0.5) * 20.0
        )
        rgb = rgb * (1.0 - s_blend) + np.clip(snow_col, 0.0, 250.0) * s_blend
        # Ensure outer 6 px rim is dark slate rock (`rim_lum < inner_lum`!)
        rim_darken = np.clip((7.0 - medt_all) / 7.0, 0.0, 1.0)[..., None] * mask[..., None]
        rgb = rgb * (1.0 - 0.35 * rim_darken) + c_riser * (0.35 * rim_darken)
        height += s_blend[..., 0] * 0.08
        ink = np.maximum(ink, np.clip(1.6 - np.abs(sedt - 1.0), 0.0, 1.0) * snow_mask * 0.48)
    elif style == "coastal_wet":
        wet = np.clip(1.0 - medt_all / 28.0, 0.0, 1.0)[..., None]
        rgb *= 1.0 - 0.30 * wet
        m_noise = warped_fbm(size, seed=seed + 455, min_freq=3, max_freq=10, warp_px=14.0)
        sea_raw = mask & (medt_all < 40.0) & (medt_all > 6.0) & (m_noise > 0.62)
        sea_moss = keep_largest_components(ndimage.binary_closing(sea_raw, iterations=2), max_count=2, min_area=220)
        synth_moss_overlay(rgb, height, ink, sea_moss, seed=seed + 460, palette="coastal")

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.44, outer_ink_px=2.3, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.04)


def synth_snow_boulder_cluster(
    seed: int,
    size: int = 416,
    base_grain_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize a solid, cohesive 3-boulder interlocking snow-capped alpine granite outcrop."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5

    c_riser = np.array([34.0, 40.0, 47.0], dtype=np.float32)
    c_mid = np.array([92.0, 100.0, 108.0], dtype=np.float32)
    c_slab = np.array([144.0, 152.0, 160.0], dtype=np.float32)

    warp = warped_fbm(size, seed=seed + 31, min_freq=3, max_freq=22, warp_px=16.0)
    fine = periodic_fbm(size, min_freq=10, max_freq=64, beta=1.50, seed=seed + 53)
    cleavage = periodic_fbm(size, min_freq=8, max_freq=48, beta=1.45, anisotropy=(3.0, 0.75), angle_rad=-0.62, seed=seed + 67)

    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)

    # Shared dark-slate bedrock plinth + 3 interlocking stepped alpine granite boulders (zero disconnected shards!)
    boulders = [
        # (bcx, bcy, b_rad, b_steps, b_max_h, is_plinth)
        (cx + size * 0.01, cy + size * 0.03, size * 0.34, 1, 0.22, True),
        (cx - size * 0.11, cy - size * 0.06, size * 0.25, 4, 0.94, False),
        (cx + size * 0.14, cy - size * 0.03, size * 0.20, 3, 0.78, False),
        (cx + size * 0.01, cy + size * 0.15, size * 0.18, 3, 0.68, False),
    ]
    snow_accum = np.zeros((size, size), dtype=bool)

    for b_i, (bcx, bcy, b_rad, b_steps, b_max_h, is_plinth) in enumerate(boulders):
        n_facets = 7
        facet_angs = np.linspace(0, 2 * math.pi, n_facets, endpoint=False) + rng.uniform(-0.18, 0.18, size=n_facets)
        facet_r_mult = rng.uniform(0.86, 1.10, size=n_facets)
        drift_vx, drift_vy = -size * 0.035, -size * 0.032

        for s in range(b_steps):
            frac = s / max(b_steps - 1, 1) if b_steps > 1 else 0.0
            scx = bcx + drift_vx * frac
            scy = bcy + drift_vy * frac
            rad = b_rad * (1.0 - 0.42 * frac)
            step_wob = periodic_fbm(size, 3, 16, seed=seed + 80 + b_i * 13 + s)
            dx = (xx - scx) + (warp - 0.5) * 24.0
            dy = (yy - scy) + (step_wob - 0.5) * 22.0

            poly_d = np.zeros_like(xx)
            for fa, fm in zip(facet_angs, facet_r_mult):
                poly_d = np.maximum(poly_d, (dx * math.cos(fa) + dy * math.sin(fa)) / max(rad * fm, 1.0))
            d_norm = 0.78 * poly_d + 0.22 * (np.hypot(dx, dy) / max(rad, 1.0))
            smask = d_norm < 1.0
            if not smask.any():
                continue

            step_h = (0.18 if is_plinth else 0.26) + (b_max_h - 0.26) * frac + 0.03 * fine
            take = smask & (step_h >= height - 0.01)
            if not take.any():
                continue

            # Inter-boulder shadow valley cast onto plinth and adjacent boulders
            if not is_plinth and s == 0:
                ao_ring = (d_norm >= 1.0) & (d_norm < 1.14) & mask
                rgb = np.where(ao_ring[..., None], rgb * 0.56, rgb)

            gy_d, gx_d = np.gradient(ndimage.gaussian_filter(d_norm, sigma=1.4))
            gnorm = np.hypot(gx_d, gy_d) + 1e-6
            se_facing = np.clip(((gx_d / gnorm) * 0.707 + (gy_d / gnorm) * 0.707) * 0.55 + 0.45, 0.0, 1.0)
            nw_facing = 1.0 - se_facing

            sedt = ndimage.distance_transform_edt(smask).astype(np.float32)
            riser_w = 6.0 + 13.0 * se_facing + 3.0 * (warp - 0.5)
            on_riser = sedt < riser_w
            riser_t = np.clip(sedt / np.maximum(riser_w, 1.0), 0.0, 1.0)

            slab_tone = np.clip(0.28 + 0.44 * frac + 0.20 * nw_facing + 0.20 * (fine - 0.45), 0.0, 1.0)[..., None]
            slab_col = (c_riser * 1.18 if is_plinth else c_mid) + (c_slab - c_mid) * (slab_tone * (0.45 if is_plinth else 1.0))
            if base_grain_rgb is not None:
                g_crop = base_grain_rgb[:size, :size].astype(np.float32)
                g_lum = g_crop.mean(axis=-1, keepdims=True) / max(float(g_crop.mean()), 1.0)
                slab_col = np.clip(slab_col * (0.74 + 0.26 * g_lum), 0.0, 255.0)

            riser_lit = c_riser * (0.78 + 0.44 * cleavage[..., None]) * se_facing[..., None] + (
                c_mid * (0.72 + 0.24 * cleavage[..., None]) * nw_facing[..., None]
            )
            lip_band = np.exp(-0.5 * ((sedt - riser_w) / 1.6) ** 2) * (0.32 + 0.60 * nw_facing)
            scol = np.where(on_riser[..., None], riser_lit + (slab_col - riser_lit) * np.power(riser_t, 2.3)[..., None], slab_col)
            scol += lip_band[..., None] * (12.0 if is_plinth else 24.0)

            terrace_h = np.where(on_riser, np.maximum(0.08, step_h - 0.14 * (1.0 - riser_t)), step_h)
            foot_ink = np.clip(2.0 - sedt, 0.0, 1.0) * take * mask * 0.82
            crest_ink = np.exp(-0.5 * ((sedt - riser_w) / 1.1) ** 2) * take * 0.45
            step_ink = np.maximum(foot_ink if not is_plinth else 0.0, crest_ink)

            rgb = np.where(take[..., None], scol, rgb)
            height = np.where(take, terrace_h, height)
            ink = np.where(take, np.maximum(ink * 0.28, step_ink), ink)
            mask |= smask

            # Cohesive directional NW snow cap on top terrace of each of the 3 boulders!
            if not is_plinth and s == b_steps - 1:
                local_nw = np.clip((-(xx - scx) * 0.72 - (yy - scy) * 0.68) / max(rad * 1.1, 1.0) * 0.5 + 0.5, 0.0, 1.0)
                cap_raw = smask & (sedt > 5.0) & ((0.58 * local_nw + 0.42 * warp) > 0.46)
                cap_clean = keep_largest_components(
                    ndimage.binary_opening(ndimage.binary_closing(cap_raw, iterations=2), iterations=1),
                    max_count=1,
                    min_area=140,
                )
                snow_accum |= cap_clean

    mask = keep_largest_components(ndimage.binary_closing(mask, iterations=2), max_count=1, min_area=400)
    medt_all = ndimage.distance_transform_edt(mask).astype(np.float32)

    # Apply sculpted glacier-blue / sunlit-white snow caps while keeping dark slate outer rim!
    snow_mask = snow_accum & mask & (medt_all > 7.0)
    sedt = ndimage.distance_transform_edt(snow_mask).astype(np.float32)
    s_blend = np.clip(sedt / 3.5, 0.0, 1.0)[..., None]
    nw_global = np.clip((-(xx - cx) * 0.72 - (yy - cy) * 0.68) / (size * 0.42) * 0.5 + 0.5, 0.0, 1.0)
    snow_col = (
        np.array([178.0, 198.0, 222.0], dtype=np.float32)
        + nw_global[..., None] * np.array([62.0, 50.0, 30.0])
        + (fine[..., None] - 0.5) * 16.0
    )
    rgb = rgb * (1.0 - s_blend) + np.clip(snow_col, 0.0, 248.0) * s_blend
    rim_darken = np.clip((7.5 - medt_all) / 7.5, 0.0, 1.0)[..., None] * mask[..., None]
    rgb = rgb * (1.0 - 0.38 * rim_darken) + c_riser * (0.38 * rim_darken)
    height += s_blend[..., 0] * 0.07
    ink = np.maximum(ink, np.clip(1.5 - np.abs(sedt - 1.0), 0.0, 1.0) * snow_mask * 0.44)

    crack1 = np.abs(warped_fbm(size, seed=seed + 211, min_freq=3, max_freq=12, warp_px=20.0) - 0.5)
    ink = np.maximum(ink, np.clip((0.013 - crack1) * 50.0, 0.0, 0.58) * mask * (~snow_mask))

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.42, outer_ink_px=2.2, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.04)


def synth_mossy_fallen_log(
    seed: int,
    hollow: bool = False,
    style: str = "woodland_mossy",
) -> np.ndarray:
    """Synthesize chunky 100-120px thick cylindrical fallen log with splintered spikes, angled stubs & 3D roll."""
    w, h = 528, 248
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    height = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    ink = np.zeros((h, w), dtype=np.float32)

    noise = warped_fbm(w, seed=seed + 13, min_freq=4, max_freq=52, warp_px=13.0)[:h, :w]
    wood_fiber = periodic_fbm(w, min_freq=8, max_freq=116, beta=1.38, anisotropy=(6.4, 0.62), angle_rad=-0.05, seed=seed + 29)[:h, :w]
    bark_plate = warped_fbm(w, seed=seed + 41, min_freq=6, max_freq=42, warp_px=9.0)[:h, :w]

    # Chunky curved ancient trunk spine (`sr = 58 -> 45 px` => `92-122 px` solid barrel thickness!)
    ts = np.linspace(0.0, 1.0, 200)
    sx = 44.0 + ts * (w - 88.0)
    bend_amp = 17.0 if style != "deadwood" else 21.0
    sy = h * 0.52 - 12.0 * (ts - 0.5) + bend_amp * np.sin(ts * math.pi * 1.25 + (0.4 if style == "bark_mossy" else 0.0))
    root_flare = 1.0 + 0.24 * np.power(np.clip((0.20 - ts) / 0.20, 0.0, 1.0), 1.5)
    base_r0 = 59.0 if style in ("woodland_mossy", "bark_mossy") else 52.0
    sr = (base_r0 - 12.0 * ts) * root_flare * (1.0 + 0.06 * np.sin(ts * 6.2 + 0.5))

    dx = xx[..., None] - sx[None, None, ::2]
    dy = yy[..., None] - sy[None, None, ::2]
    rr = sr[None, None, ::2]
    dist = np.hypot(dx, dy)
    idx = np.argmin(dist / rr, axis=-1)
    best_t = ts[::2][idx]
    best_y = dy[np.arange(h)[:, None], np.arange(w)[None, :], idx]
    best_r = rr[0, 0, idx]
    cross = best_y / np.maximum(best_r, 1.0)  # -1 on sunlit top/NW flank, +1 on shaded bottom/SE flank!

    # Coarse jagged triangular timber splinters at broken ends (3-4 bold spikes, not tiny sine waves!)
    saw_l = np.abs(((cross * 1.85 + 0.35) % 1.0) * 2.0 - 1.0)
    saw_r = np.abs(((cross * 2.15 - 0.25) % 1.0) * 2.0 - 1.0)
    spl_l = 0.045 + 0.095 * saw_l + 0.032 * (noise - 0.5)
    spl_r = 0.955 - 0.100 * saw_r - 0.032 * (noise - 0.5)
    in_trunk = (np.abs(cross) < 1.0 + (noise - 0.5) * 0.14) & (best_t > spl_l) & (best_t < spl_r)

    # Low-angle (`20-34 deg`) broken limbs & root spurs hugging trunk flow so barrel stays super thick!
    stubs = [
        (0.12, -1.0, -2.62, 56.0, 23.0),
        (0.14, 1.0, 2.58, 52.0, 21.0),
        (0.38, -1.0, -0.52, 66.0, 20.0),
        (0.68, 1.0, 0.48, 60.0, 18.5),
    ]
    stub_mask = np.zeros((h, w), dtype=bool)
    stub_h = np.zeros((h, w), dtype=np.float32)
    stub_cross = np.zeros((h, w), dtype=np.float32)
    for b_t, b_sign, b_ang, b_len, b_w0 in stubs:
        bx0 = float(np.interp(b_t, ts, sx))
        by0 = float(np.interp(b_t, ts, sy)) + b_sign * float(np.interp(b_t, ts, sr)) * 0.56
        bts = np.linspace(0.0, 1.0, 36)
        curve_b = rng.uniform(-0.18, 0.18)
        bsx = bx0 + np.cos(b_ang + curve_b * bts) * bts * b_len
        bsy = by0 + np.sin(b_ang + curve_b * bts) * bts * b_len
        bsw = b_w0 * np.power(1.0 - bts * 0.74, 1.10) + 2.5
        bdx = xx[..., None] - bsx[None, None, :]
        bdy = yy[..., None] - bsy[None, None, :]
        bdist = np.hypot(bdx, bdy)
        b_idx = np.argmin(bdist / bsw[None, None, :], axis=-1)
        brel = np.take_along_axis(bdist / bsw[None, None, :], b_idx[..., None], axis=-1)[..., 0] + (noise - 0.5) * 0.14
        inside_b = brel < 1.0
        iy_g, ix_g = np.indices(b_idx.shape)
        bc_val = np.clip(bdy[iy_g, ix_g, b_idx] / np.maximum(bsw[b_idx], 1.0), -1.0, 1.0)
        bh = np.sqrt(np.clip(1.0 - brel * brel, 0.0, 1.0)) * 0.66 + 0.08 * wood_fiber
        take_b = inside_b & (bh >= stub_h)
        stub_h = np.where(take_b, bh, stub_h)
        stub_cross = np.where(take_b, bc_val, stub_cross)
        stub_mask |= inside_b

    full_wood = in_trunk | stub_mask
    mask |= full_wood
    cyl = np.sqrt(np.clip(1.0 - cross * cross, 0.0, 1.0))
    trunk_h = np.where(in_trunk, 0.34 + 0.58 * cyl + 0.09 * wood_fiber, 0.0)
    use_trunk = in_trunk & (trunk_h >= stub_h - 0.04)
    eff_cross = np.where(use_trunk, cross, stub_cross)
    height = np.maximum(trunk_h, stub_h)

    # Exposed splintered heartwood wedges at broken ends
    heartwood = in_trunk & (
        (best_t < spl_l + 0.095 * (1.0 - 0.25 * np.abs(cross)) + 0.038 * (wood_fiber - 0.5))
        | (best_t > spl_r - 0.095 * (1.0 - 0.25 * np.abs(cross)) + 0.038 * (wood_fiber - 0.5))
    )
    # Deep craggy longitudinal bark ridges + strong cylindrical NW-sun / SE-shadow roll!
    bark_furrow = (
        0.48 * wood_fiber
        + 0.36 * (0.5 + 0.5 * np.cos(eff_cross * 15.0 + noise * 4.8))
        + 0.16 * bark_plate
    )
    cyl_sun = np.clip((-eff_cross + 0.22) * 0.68 + 0.38, 0.04, 1.0)  # bright on top/NW, deep umber on bottom/SE!

    if style == "deadwood":
        c_bark_d = np.array([46.0, 36.0, 26.0], dtype=np.float32)
        c_bark_m = np.array([112.0, 92.0, 68.0], dtype=np.float32)
        c_bark_l = np.array([168.0, 146.0, 114.0], dtype=np.float32)
    else:
        c_bark_d = np.array([28.0, 19.0, 13.0], dtype=np.float32)
        c_bark_m = np.array([92.0, 66.0, 42.0], dtype=np.float32)
        c_bark_l = np.array([148.0, 114.0, 74.0], dtype=np.float32)

    c_heart_d = np.array([96.0, 68.0, 40.0], dtype=np.float32)
    c_heart_l = np.array([182.0, 146.0, 94.0], dtype=np.float32)

    bf = np.clip(0.54 * bark_furrow + 0.52 * cyl_sun - 0.08, 0.0, 1.0)[..., None]
    bark_col = np.where(bf < 0.48, c_bark_d + (c_bark_m - c_bark_d) * (bf / 0.48), c_bark_m + (c_bark_l - c_bark_m) * ((bf - 0.48) / 0.52))
    hw_t = np.clip(0.55 * wood_fiber + 0.45 * cyl_sun, 0.0, 1.0)[..., None]
    wood_col = c_heart_d + (c_heart_l - c_heart_d) * hw_t
    rgb = np.where(heartwood[..., None], wood_col, bark_col)

    ink_furrow = np.clip((0.28 - bark_furrow) * 3.8, 0.0, 0.78) * full_wood * (~heartwood)
    hw_edt = ndimage.distance_transform_edt(~heartwood).astype(np.float32)
    hw_rim = np.clip(1.8 - hw_edt, 0.0, 1.0) * in_trunk * 0.72
    ink = np.maximum(ink, np.maximum(ink_furrow, hw_rim))

    # Natural split-open hollowed right end + narrow weathered bark cleft (ZERO pitch-black center canoe hole!)
    cav = np.zeros_like(in_trunk)
    if hollow:
        # Hollowed right trunk mouth (`best_t > 0.70`) + narrow weathered split seam tapering toward center
        end_open = np.clip((best_t - 0.66) / 0.28, 0.0, 1.0)
        seam_taper = np.exp(-0.5 * ((best_t - 0.56) / 0.16) ** 2) * 0.22
        cav_half_w = 0.42 * end_open + seam_taper + 0.06 * (noise - 0.5)
        cav = in_trunk & (best_t > 0.38) & (cav_half_w > 0.08) & (np.abs(cross - 0.05) < cav_half_w)
        if cav.any():
            cedt = ndimage.distance_transform_edt(cav).astype(np.float32)
            # Warm fibrous rotted chestnut interior (`#3E2618 .. #7E5434`), NEVER pure black!
            rot_t = np.clip(0.55 * wood_fiber + 0.45 * np.clip(1.0 - cedt / 18.0, 0.25, 1.0), 0.0, 1.0)[..., None]
            rot_col = np.array([54.0, 34.0, 21.0], dtype=np.float32) + rot_t * np.array([56.0, 38.0, 22.0])
            rgb = np.where(cav[..., None], rot_col, rgb)
            height = np.where(cav, 0.20 + 0.10 * wood_fiber, height)
            ink = np.maximum(ink, np.clip(2.2 - cedt, 0.0, 1.0) * cav * 0.85)

    # Cohesive plush 3D woodland moss blankets draped along the sunlit upper ridge!
    if style != "deadwood":
        moss_n = warped_fbm(w, seed=seed + 99, min_freq=2, max_freq=10, warp_px=16.0)[:h, :w]
        trunk_dil = ndimage.binary_dilation(in_trunk, iterations=3)
        thresh_m = 0.44 if style == "woodland_mossy" else 0.52
        moss_raw = trunk_dil & (~heartwood) & (~cav) & (cross < 0.38) & (cross > -0.96) & (moss_n > thresh_m)
        moss = keep_largest_components(
            ndimage.binary_opening(ndimage.binary_closing(moss_raw, iterations=3), iterations=1),
            max_count=3,
            min_area=260,
        )
        mask |= moss
        moss_sh = ndimage.shift(moss.astype(np.float32), shift=(4.5, 4.0), order=1) > 0.3
        rgb = np.where((moss_sh & mask & (~moss))[..., None], rgb * 0.68, rgb)
        synth_moss_overlay(rgb, height, ink, moss, seed=seed + 105, palette="woodland")

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.52, outer_ink_px=2.3, seed=seed)
    return trim_and_fit_rgba(out, max_dim=480, pad_frac=0.04)


def synth_fern_or_bracken(seed: int, multi_cluster: bool = False, size: int = 384) -> np.ndarray:
    """Synthesize crisp hand-inked asymmetric pinnate woodland fern / bracken cluster."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")

    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine = warped_fbm(size, seed=seed + 17, min_freq=8, max_freq=72, warp_px=7.0)

    centers = (
        [
            (size * 0.36, size * 0.42, 0.33),
            (size * 0.65, size * 0.52, 0.30),
            (size * 0.47, size * 0.66, 0.26),
        ]
        if multi_cluster
        else [(size * 0.50, size * 0.50, 0.42)]
    )

    for cx, cy, max_r_frac in centers:
        for tier in (0, 1):
            n_fronds = (9 if multi_cluster else 11) if tier == 0 else (6 if multi_cluster else 8)
            ang_base = rng.uniform(0, 2 * math.pi)
            for fi in range(n_fronds):
                # Organic asymmetric spacing & varied frond lengths (breaks spoke-wheel look!)
                ang = ang_base + fi * (2 * math.pi / n_fronds) + rng.uniform(-0.28, 0.28)
                flen = size * max_r_frac * rng.uniform(0.62, 1.06) * (0.82 if tier == 1 else 1.0)
                curve = rng.uniform(-0.32, 0.32)
                ca, sa = math.cos(ang), math.sin(ang)
                ux = (xx - cx) * ca + (yy - cy) * sa
                uy = -(xx - cx) * sa + (yy - cy) * ca
                t_raw = ux / max(flen, 1.0)
                uy_c = uy - curve * flen * (np.clip(t_raw, 0.0, 1.2) ** 1.8)
                # Forward-swept rounded oblong pinnae leaflets!
                t_swept = t_raw - 0.16 * (np.abs(uy_c) / max(flen * 0.2, 1.0))

                in_t = (t_raw > 0.03) & (t_raw < 1.0)
                env = flen * 0.23 * np.sin(np.clip(t_raw, 0.0, 1.0) * math.pi) * (1.0 - 0.22 * np.clip(t_raw, 0.0, 1.0))
                n_pinnae = rng.uniform(9.5, 12.5)
                # Rounded dome leaflet lobes (`sqrt(max(sin, 0))` -> plump rounded leaflets, not sharp triangles!)
                lobe = np.sqrt(np.clip(0.5 + 0.5 * np.cos(t_swept * 2.0 * math.pi * n_pinnae), 0.0, 1.0))
                pinna_reach = env * (0.20 + 0.80 * lobe) * (0.92 + 0.16 * fine)
                stem = in_t & (np.abs(uy_c) < 1.8)
                fmask = (in_t & (np.abs(uy_c) < pinna_reach)) | stem
                if not fmask.any():
                    continue

                # Cast soft AO onto lower fronds
                sh_ux = (xx - cx - 4.0) * ca + (yy - cy - 5.0) * sa
                sh_uy = -(xx - cx - 4.0) * sa + (yy - cy - 5.0) * ca
                sh = mask & (~fmask) & (sh_ux > 0) & (sh_ux < flen) & (np.abs(sh_uy) < env * 1.05)
                rgb = np.where(sh[..., None], rgb * 0.76, rgb)

                hue_jit = rng.uniform(-10.0, 12.0)
                c_dark = np.array([26.0, 50.0, 22.0], dtype=np.float32)
                c_mid = np.array([62.0 + hue_jit * 0.6, 102.0 + hue_jit * 0.4, 36.0], dtype=np.float32)
                c_tip = np.array([118.0 + hue_jit, 150.0 + hue_jit * 0.5, 52.0], dtype=np.float32)

                # Deep forest shadow at rosette center, sunlit olive-emerald toward tips
                center_ao = np.clip(t_raw / 0.35, 0.25, 1.0)
                tone = np.clip(((0.22 if tier == 0 else 0.48) + 0.38 * np.clip(t_raw, 0.0, 1.0) + 0.22 * (fine - 0.4)) * center_ao, 0.0, 1.0)[..., None]
                fcol = np.where(
                    tone < 0.5,
                    c_dark + (c_mid - c_dark) * (tone * 2.0),
                    c_mid + (c_tip - c_mid) * ((tone - 0.5) * 2.0),
                )
                fcol = np.where(stem[..., None], fcol * 1.14, fcol)

                fedt = ndimage.distance_transform_edt(fmask).astype(np.float32)
                f_ink = np.clip(1.65 - fedt, 0.0, 1.0) * fmask * 0.84
                fh = (0.30 if tier == 0 else 0.58) + 0.16 * np.clip(fedt / 5.5, 0.0, 1.0)

                rgb = np.where(fmask[..., None], fcol, rgb)
                height = np.where(fmask, fh, height)
                ink = np.where(fmask, f_ink, ink)
                mask |= fmask

    if multi_cluster:
        for _ in range(6):
            bx = rng.uniform(size * 0.28, size * 0.72)
            by = rng.uniform(size * 0.30, size * 0.72)
            if not mask[int(by), int(bx)]:
                continue
            for ox, oy in [(0.0, 0.0), (5.0, 2.5), (-3.5, 4.5)]:
                bd = np.hypot(xx - (bx + ox), yy - (by + oy))
                bmask = bd < 4.0
                bcol = np.array([178.0, 50.0, 34.0], dtype=np.float32) + np.clip(3.0 - bd, 0.0, 3.0)[..., None] * 14.0
                rgb = np.where(bmask[..., None], bcol, rgb)
                height = np.where(bmask, 0.84, height)
                ink = np.where((bd >= 2.9) & (bd < 4.4), 0.85, ink)

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.34, outer_ink_px=1.7, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_desert_cactus_barrel(seed: int, size: int = 320) -> np.ndarray:
    """Synthesize ribbed 3D desert barrel cactus cluster with directional NW/SE shading, spines & muted bud."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    warp = warped_fbm(size, seed=seed + 19, min_freq=5, max_freq=56, warp_px=8.0)

    globes = [
        (size * 0.44, size * 0.46, size * 0.27, 13, True),
        (size * 0.69, size * 0.60, size * 0.16, 10, False),
        (size * 0.31, size * 0.68, size * 0.13, 9, False),
    ]
    for gx, gy, grad, n_ribs, has_bloom in globes:
        dx, dy = xx - gx + (warp - 0.5) * 5.5, yy - gy + (warp - 0.5) * 5.5
        d = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) + 0.06 * np.sin(d * 0.11)
        # Sharp V-folded barrel ribs (`power(..., 0.65)` -> crisp ridge crests & deep rib valleys)
        rib_wave = np.power(0.5 + 0.5 * np.cos(ang * n_ribs), 0.70)
        eff_r = grad * (0.87 + 0.13 * rib_wave + 0.05 * (warp - 0.5))
        gmask = d < eff_r
        sh = (np.hypot(xx - gx - 6.0, yy - gy - 7.0) < eff_r * 1.06) & mask & (~gmask)
        rgb = np.where(sh[..., None], rgb * 0.62, rgb)

        dome = np.sqrt(np.clip(1.0 - (d / np.maximum(eff_r, 1.0)) ** 2, 0.0, 1.0))
        nw_globe = np.clip((-dx - dy) / (grad * 1.45) * 0.5 + 0.5, 0.0, 1.0)
        gh = 0.28 + 0.54 * dome + 0.14 * rib_wave

        c_shd = np.array([68.0, 76.0, 50.0], dtype=np.float32)
        c_mid = np.array([110.0, 125.0, 82.0], dtype=np.float32)   # `#6E7D52` muted dusty olive-sage
        c_sun = np.array([138.0, 148.0, 104.0], dtype=np.float32)  # `#8A9468` sun-bleached sage
        t_c = np.clip(0.46 * nw_globe + 0.38 * rib_wave + 0.16 * dome + 0.14 * (warp - 0.5), 0.0, 1.0)[..., None]
        gcol = np.where(t_c < 0.5, c_shd + (c_mid - c_shd) * (t_c * 2.0), c_mid + (c_sun - c_mid) * ((t_c - 0.5) * 2.0))
        # Dark recessed center crown & deep rib troughs
        crown_ao = np.clip(d / (grad * 0.28), 0.62, 1.0)[..., None]
        gcol *= crown_ao

        # Crisp warm-tan needle clusters along rib crests
        for ri in range(n_ribs):
            ra = ri * (2.0 * math.pi / n_ribs)
            for rf in (0.42, 0.68, 0.88):
                sx = gx + math.cos(ra) * grad * rf
                sy = gy + math.sin(ra) * grad * rf
                sdx, sdy = xx - sx, yy - sy
                sd = np.hypot(sdx, sdy)
                sang = np.arctan2(sdy, sdx)
                sp = (sd < 4.2 * (0.32 + 0.68 * np.power(np.abs(np.cos(sang * 3.0 + ri)), 1.6))) & gmask
                gcol = np.where(sp[..., None], gcol * 0.40 + np.array([204.0, 186.0, 144.0], dtype=np.float32) * 0.60, gcol)

        if has_bloom:
            # Subtle dry warm-ochre / straw crown tuft
            bd = np.hypot(xx - gx, yy - gy)
            bang = np.arctan2(yy - gy, xx - gx)
            petal1 = grad * 0.14 * (0.82 + 0.18 * np.cos(bang * 6.0 + 0.4))
            petal2 = grad * 0.07 * (0.85 + 0.15 * np.cos(bang * 5.0))
            bm1, bm2 = bd < petal1, bd < petal2
            gcol = np.where(bm1[..., None], np.array([166.0, 132.0, 86.0], dtype=np.float32) * (0.84 + 0.24 * nw_globe[..., None]), gcol)
            gcol = np.where(bm2[..., None], np.array([196.0, 170.0, 118.0], dtype=np.float32), gcol)
            gh = np.where(bm1, gh + 0.08, gh)

        gedt = ndimage.distance_transform_edt(gmask).astype(np.float32)
        rib_ink = np.clip((0.18 - rib_wave) * 3.2, 0.0, 0.48) * gmask * (d > grad * 0.20)
        g_ink = np.maximum(np.clip(1.8 - gedt, 0.0, 1.0) * gmask * 0.72, rib_ink)

        rgb = np.where(gmask[..., None], gcol, rgb)
        height = np.where(gmask, gh, height)
        ink = np.where(gmask, g_ink, ink)
        mask |= gmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.36, outer_ink_px=1.7, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_prickly_pear(seed: int, size: int = 320) -> np.ndarray:
    """Synthesize asymmetric 3D-shaded dusty olive-sage prickly-pear pads with warm tan spines."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    warp = warped_fbm(size, seed=seed + 43, min_freq=5, max_freq=56, warp_px=9.0)

    cx, cy = size * 0.48, size * 0.52
    pads = [(cx, cy, 0.3, 36.0, 26.0, 0.30)]
    pad_angs = [-2.55, -1.62, -0.58, 0.36, 1.42, 2.38]
    for i, base_a in enumerate(pad_angs):
        ang = base_a + rng.uniform(-0.18, 0.18)
        px = cx + math.cos(ang) * rng.uniform(33.0, 45.0)
        py = cy + math.sin(ang) * rng.uniform(33.0, 45.0)
        pads.append((px, py, ang, rng.uniform(30.0, 38.0), rng.uniform(19.0, 24.0), 0.54))
        if i in (0, 2, 4):
            ang2 = ang + rng.uniform(-0.42, 0.42)
            px2 = px + math.cos(ang2) * 34.0
            py2 = py + math.sin(ang2) * 34.0
            pads.append((px2, py2, ang2, 26.0, 17.5, 0.76))

    for p_idx, (px, py, ang, rx, ry, base_h) in enumerate(pads):
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (xx - px) * ca + (yy - py) * sa + (warp - 0.5) * 5.5
        uy = -(xx - px) * sa + (yy - py) * ca + (warp - 0.5) * 4.5
        taper = 1.0 + 0.22 * np.clip(ux / rx, -0.8, 0.85)
        d2 = (ux / rx) ** 2 + (uy / (ry * taper)) ** 2
        pmask = d2 < 1.0
        sh = (np.hypot(xx - px - 5.0, yy - py - 6.0) < rx * 1.02) & mask & (~pmask)
        rgb = np.where(sh[..., None], rgb * 0.72, rgb)

        pedt = ndimage.distance_transform_edt(pmask).astype(np.float32)
        dome = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
        ph = base_h + 0.26 * dome
        nw_pad = np.clip((-(xx - px) - (yy - py)) / (rx * 1.5) * 0.5 + 0.5, 0.0, 1.0)
        if p_idx == 0:
            c_shd, c_mid, c_sun = (
                np.array([92.0, 82.0, 58.0], dtype=np.float32),
                np.array([118.0, 108.0, 78.0], dtype=np.float32),
                np.array([144.0, 132.0, 98.0], dtype=np.float32),
            )
        else:
            # `#6E7D52 .. #8A9468` muted dusty olive-sage
            c_shd, c_mid, c_sun = (
                np.array([74.0, 84.0, 56.0], dtype=np.float32),
                np.array([110.0, 125.0, 82.0], dtype=np.float32),
                np.array([138.0, 148.0, 104.0], dtype=np.float32),
            )
        pt = np.clip(0.50 * nw_pad + 0.30 * dome + 0.24 * (warp - 0.45), 0.0, 1.0)[..., None]
        pcol = np.where(pt < 0.5, c_shd + (c_mid - c_shd) * (pt * 2.0), c_mid + (c_sun - c_mid) * ((pt - 0.5) * 2.0))

        # Warm-tan spines & glochid tufts
        for _ in range(9):
            ax = px + rng.uniform(-0.60, 0.60) * rx
            ay = py + rng.uniform(-0.60, 0.60) * ry
            ad = np.hypot(xx - ax, yy - ay)
            sp = (ad < 1.65) & pmask & (pedt > 3.5)
            pcol = np.where(sp[..., None], pcol * 0.42 + np.array([202.0, 184.0, 142.0], dtype=np.float32) * 0.58, pcol)

        pink = np.clip(1.75 - pedt, 0.0, 1.0) * pmask * 0.70
        rgb = np.where(pmask[..., None], pcol, rgb)
        height = np.where(pmask, ph, height)
        ink = np.where(pmask, pink, ink)
        mask |= pmask

    # 2 small muted dusty-ochre rim buds
    for px, py, ang, rx, _, _ in pads[-2:]:
        fx = px + math.cos(ang) * (rx * 0.76)
        fy = py + math.sin(ang) * (rx * 0.76)
        fd = np.hypot(xx - fx, yy - fy) + (warp - 0.5) * 1.8
        fmask = fd < 5.0
        nw_b = np.clip((-(xx - fx) - (yy - fy)) / 7.0 * 0.5 + 0.5, 0.0, 1.0)[..., None]
        fcol = np.array([154.0, 114.0, 74.0], dtype=np.float32) + nw_b * np.array([34.0, 32.0, 22.0])
        rgb = np.where(fmask[..., None], fcol, rgb)
        height = np.where(fmask, 0.88, height)
        ink = np.where((fd >= 3.9) & (fd < 5.3), 0.68, ink)
        mask |= fmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.34, outer_ink_px=1.6, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_swamp_cattails(seed: int, size: int = 320) -> np.ndarray:
    """Synthesize asymmetric wind-arched wetland sedge/reed clumps & slender dark cattail spikes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine = periodic_fbm(size, min_freq=10, max_freq=76, seed=seed + 17)

    # 3 asymmetric offset tussock clumps (eliminates 360-degree radial sea-urchin look!)
    tussocks = [
        (size * 0.37, size * 0.57, -0.55, 16, 0.42),
        (size * 0.63, size * 0.46, -0.20, 14, 0.38),
        (size * 0.49, size * 0.64, -0.95, 11, 0.32),
    ]
    for tx0, ty0, mean_ang, n_blades, len_frac in tussocks:
        bd = np.hypot(xx - tx0, yy - ty0) + (fine - 0.5) * 8.0
        b_pad = bd < 16.0
        rgb = np.where(b_pad[..., None], np.array([32.0, 48.0, 22.0], dtype=np.float32), rgb)
        height = np.where(b_pad, 0.24, height)
        mask |= b_pad

        for bi in range(n_blades):
            # Fan blades asymmetrically around `mean_ang` (`±1.35 rad` wind-swept arc, not a uniform wheel!)
            spread = (bi / max(n_blades - 1, 1) - 0.5) * 2.65 + rng.uniform(-0.18, 0.18)
            ang = mean_ang + spread
            blen = size * len_frac * rng.uniform(0.62, 1.08)
            curve = rng.uniform(0.14, 0.42) * (1.0 if spread >= 0 else -1.0)
            ca, sa = math.cos(ang), math.sin(ang)
            ux = (xx - tx0) * ca + (yy - ty0) * sa
            t = ux / blen
            uy = -(xx - tx0) * sa + (yy - ty0) * ca - curve * blen * (np.clip(t, 0.0, 1.1) ** 1.9)
            bw = rng.uniform(3.4, 5.4) * np.sin(np.clip(t * 0.90 + 0.10, 0.0, 1.0) * math.pi) * (1.0 - 0.35 * np.clip(t, 0.0, 1.0))
            bmask = (t > -0.02) & (t < 1.0) & (np.abs(uy) < bw)
            if not bmask.any():
                continue
            # Shadow onto earlier blades
            sh = mask & (~bmask) & (np.abs(uy - 3.0) < bw * 1.1) & (t > 0.0) & (t < 0.95)
            rgb = np.where(sh[..., None], rgb * 0.76, rgb)

            hue_j = rng.uniform(-10.0, 14.0)
            t_cl = np.clip(t, 0.0, 1.0)[..., None]
            bcol = (
                np.array([30.0 + hue_j * 0.4, 58.0 + hue_j * 0.4, 22.0], dtype=np.float32)
                + t_cl * np.array([66.0, 62.0, 20.0])
            )
            bedt = ndimage.distance_transform_edt(bmask).astype(np.float32)
            rgb = np.where(bmask[..., None], bcol, rgb)
            height = np.where(bmask, 0.30 + 0.34 * np.clip(t, 0.0, 1.0), height)
            ink = np.where(bmask, np.clip(1.25 - bedt, 0.0, 1.0) * 0.74, ink)
            mask |= bmask

    # 3 slender velvety dark-brown cattail spikes (`4.2 px` half-width, never fat hot-dogs!)
    spikes = [
        (size * 0.37, size * 0.57, -0.72, 54.0),
        (size * 0.63, size * 0.46, -0.32, 48.0),
        (size * 0.45, size * 0.59, -1.18, 44.0),
    ]
    for sx_b, sy_b, ang, r0 in spikes:
        ca, sa = math.cos(ang), math.sin(ang)
        ux_s = (xx - sx_b) * ca + (yy - sy_b) * sa
        uy_s = -(xx - sx_b) * sa + (yy - sy_b) * ca
        stalk = (ux_s > 2.0) & (ux_s < r0 + 24.0) & (np.abs(uy_s) < 1.65)
        rgb = np.where(stalk[..., None], np.array([92.0, 112.0, 46.0], dtype=np.float32), rgb)
        height = np.where(stalk, 0.68, height)
        mask |= stalk

        sx0, sy0 = sx_b + ca * r0, sy_b + sa * r0
        ux = (xx - sx0) * ca + (yy - sy0) * sa
        uy = -(xx - sx0) * sa + (yy - sy0) * ca
        smask = (((ux / 15.5) ** 2 + (uy / 4.4) ** 2) < 1.0)
        sedt = ndimage.distance_transform_edt(smask).astype(np.float32)
        nw_s = np.clip((-uy) / 4.4 * 0.5 + 0.5, 0.0, 1.0)[..., None]
        scol = np.array([54.0, 31.0, 18.0], dtype=np.float32) + nw_s * np.array([46.0, 28.0, 16.0])
        rgb = np.where(smask[..., None], scol, rgb)
        height = np.where(smask, 0.88, height)
        ink = np.where(smask, np.clip(1.5 - sedt, 0.0, 1.0) * 0.86, ink)
        mask |= smask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.38, outer_ink_px=1.6, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_dune_grass_tuft(seed: int, size: int = 280) -> np.ndarray:
    """Synthesize graceful painterly top-down marram/savanna grass tussock with wind-arched ribbons."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine = periodic_fbm(size, min_freq=8, max_freq=64, seed=seed + 23)

    # 3 tightly clustered asymmetric tussock hearts; blades radiate 360 deg (no bare root circle!) while wind-arching gently SE
    crowns = [
        (size * 0.45, size * 0.47, 13, 0.34),
        (size * 0.56, size * 0.44, 11, 0.30),
        (size * 0.49, size * 0.56, 10, 0.28),
    ]
    blades: list[tuple[float, float, float, float, float, float, float, float]] = []
    for ci, (cx0, cy0, n_b, len_frac) in enumerate(crowns):
        ang_off = float(rng.uniform(0.0, 2.0 * math.pi))
        for bi in range(n_b):
            ang = ang_off + bi * (2.0 * math.pi / n_b) + float(rng.uniform(-0.24, 0.24))
            # Wind from NW -> SE (`0.72 rad`): leeward SE blades sweep longer, windward NW blades shorter & arched
            se_align = 0.5 + 0.5 * math.cos(ang - 0.72)
            blen = size * len_frac * (0.64 + 0.42 * se_align) * float(rng.uniform(0.76, 1.08))
            # Gentle wind-drift curve bending cross-wind blades toward SE (`sin(0.72 - ang)`) + organic wave
            curve = 0.28 * math.sin(0.72 - ang) + float(rng.uniform(-0.18, 0.18))
            half_w = float(rng.uniform(4.4, 6.6))
            z_ord = 0.20 * ci + 0.50 * (1.0 - se_align * 0.4) + float(rng.uniform(0.0, 0.35))
            hue_j = float(rng.uniform(-10.0, 12.0))
            blades.append((z_ord, cx0, cy0, ang, blen, curve, half_w, hue_j))

    blades.sort(key=lambda item: item[0])
    for z_ord, cx0, cy0, ang, blen, curve, half_w, hue_j in blades:
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (xx - cx0) * ca + (yy - cy0) * sa
        t = ux / max(blen, 1.0)
        t_cl = np.clip(t, 0.0, 1.05)
        uy = -(xx - cx0) * sa + (yy - cy0) * ca - curve * blen * (t_cl ** 1.75)
        bw = half_w * (np.maximum(np.sin(np.clip(t * 0.86 + 0.14, 0.0, 1.0) * math.pi), 0.0) ** 0.74) * (1.0 - 0.28 * t_cl)
        bmask = (t > -0.05) & (t < 0.98) & (np.abs(uy) < bw)
        if not bmask.any():
            continue

        sh = mask & (~bmask) & (t > 0.0) & (t < 0.96) & (np.abs(uy - 3.0) < bw * 1.14)
        rgb = np.where(sh[..., None], rgb * 0.76, rgb)

        c_root = np.array([58.0 + hue_j * 0.3, 64.0 + hue_j * 0.3, 32.0], dtype=np.float32)
        c_mid = np.array([118.0 + hue_j * 0.6, 118.0 + hue_j * 0.4, 64.0], dtype=np.float32)
        c_tip = np.array([180.0 + hue_j * 0.8, 166.0 + hue_j * 0.5, 98.0], dtype=np.float32)
        nw_lit = np.clip((-(xx - size * 0.5) - (yy - size * 0.5)) / (size * 0.65) * 0.5 + 0.5, 0.15, 0.95)
        center_ao = np.clip(np.clip(t, 0.0, 1.0) / 0.30, 0.38, 1.0)
        tone = np.clip((0.18 + 0.56 * np.clip(t, 0.0, 1.0) + 0.22 * (nw_lit - 0.45) + 0.14 * (fine - 0.45)) * center_ao, 0.0, 1.0)[..., None]
        bcol = np.where(
            tone < 0.5,
            c_root + (c_mid - c_root) * (tone * 2.0),
            c_mid + (c_tip - c_mid) * ((tone - 0.5) * 2.0),
        )
        bedt = ndimage.distance_transform_edt(bmask).astype(np.float32)
        rib_dip = 1.0 - 0.12 * np.exp(-((uy / 1.5) ** 2))
        bcol *= rib_dip[..., None]

        rgb = np.where(bmask[..., None], bcol, rgb)
        height = np.where(bmask, 0.26 + 0.44 * np.clip(z_ord, 0.0, 1.0) + 0.14 * np.clip(bedt / 4.0, 0.0, 1.0), height)
        ink = np.where(bmask, np.clip(1.2 - bedt, 0.0, 1.0) * 0.46, ink)
        mask |= bmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.26, outer_ink_px=1.25, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)


def synth_coastal_driftwood(seed: int) -> np.ndarray:
    """Synthesize thick 95-110px barrel sun-bleached coastal driftwood log with angled fork & split grain."""
    w, h = 504, 236
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    height = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    ink = np.zeros((h, w), dtype=np.float32)
    warp = warped_fbm(w, seed=seed + 7, min_freq=4, max_freq=48, warp_px=12.0)[:h, :w]
    wood_fiber = periodic_fbm(w, min_freq=8, max_freq=108, beta=1.38, anisotropy=(6.4, 0.60), angle_rad=0.05, seed=seed + 19)[:h, :w]

    # Thick sun-bleached coastal timber trunk (`sr = 52 -> 39 px` => `80-112 px` barrel!)
    ts = np.linspace(0.0, 1.0, 180)
    sx = 46.0 + ts * (w - 92.0)
    sy = h * 0.54 + 16.0 * np.sin(ts * math.pi * 1.2) - 8.0 * (ts - 0.5)
    sr = (52.0 - 11.0 * ts) * (1.0 + 0.22 * np.power(np.clip((0.20 - ts) / 0.20, 0.0, 1.0), 1.5))

    dx = xx[..., None] - sx[None, None, ::2]
    dy = yy[..., None] - sy[None, None, ::2]
    rr = sr[None, None, ::2]
    dist = np.hypot(dx, dy)
    idx = np.argmin(dist / rr, axis=-1)
    best_t = ts[::2][idx]
    best_y = dy[np.arange(h)[:, None], np.arange(w)[None, :], idx]
    best_r = rr[0, 0, idx]
    cross = best_y / np.maximum(best_r, 1.0)

    saw_l = np.abs(((cross * 1.9 + 0.3) % 1.0) * 2.0 - 1.0)
    saw_r = np.abs(((cross * 2.2 - 0.2) % 1.0) * 2.0 - 1.0)
    spl_l = 0.048 + 0.088 * saw_l + 0.030 * (warp - 0.5)
    spl_r = 0.952 - 0.092 * saw_r - 0.030 * (warp - 0.5)
    in_trunk = (np.abs(cross) < 1.0 + (warp - 0.5) * 0.15) & (best_t > spl_l) & (best_t < spl_r)
    cyl = np.sqrt(np.clip(1.0 - cross * cross, 0.0, 1.0))
    height = np.where(in_trunk, 0.34 + 0.56 * cyl + 0.09 * wood_fiber, 0.0)
    eff_cross = cross.copy()
    mask |= in_trunk

    limbs = [
        (0.14, -1.0, -2.60, 54.0, 22.0),
        (0.16, 1.0, 2.52, 48.0, 19.0),
        (0.56, -1.0, -0.48, 86.0, 23.0),
        (0.74, 1.0, 0.45, 58.0, 17.5),
    ]
    for b_t, b_sign, b_ang, b_len, b_w0 in limbs:
        bx0 = float(np.interp(b_t, ts, sx))
        by0 = float(np.interp(b_t, ts, sy)) + b_sign * float(np.interp(b_t, ts, sr)) * 0.52
        bts = np.linspace(0.0, 1.0, 40)
        bsx = bx0 + np.cos(b_ang + 0.16 * np.sin(bts * 3.0)) * (bts * b_len)
        bsy = by0 + np.sin(b_ang + 0.16 * np.sin(bts * 3.0)) * (bts * b_len)
        bsw = b_w0 * np.power(1.0 - bts * 0.76, 1.08) + 2.4
        bdx = xx[..., None] - bsx[None, None, :]
        bdy = yy[..., None] - bsy[None, None, :]
        bdist = np.hypot(bdx, bdy)
        b_idx = np.argmin(bdist / bsw[None, None, :], axis=-1)
        min_rel = np.take_along_axis(bdist / bsw[None, None, :], b_idx[..., None], axis=-1)[..., 0] + (warp - 0.5) * 0.15
        inside = min_rel < 1.0
        iy_g, ix_g = np.indices(b_idx.shape)
        bc_val = np.clip(bdy[iy_g, ix_g, b_idx] / np.maximum(bsw[b_idx], 1.0), -1.0, 1.0)
        ch = np.sqrt(np.clip(1.0 - min_rel * min_rel, 0.0, 1.0)) * 0.68 + 0.08 * wood_fiber
        overlap = inside & mask & (min_rel > 0.72) & (ch > height - 0.06)
        ink = np.where(overlap, np.maximum(ink, 0.68), ink)
        take_l = inside & (ch > height)
        eff_cross = np.where(take_l, bc_val, eff_cross)
        height = np.maximum(height, np.where(inside, ch, 0.0))
        mask |= inside

    # Sun-bleached silver-taupe driftwood with strong NW-lit / SE-shaded 3D cylinder roll!
    grain_ridge = 0.56 * wood_fiber + 0.44 * (0.5 + 0.5 * np.cos(eff_cross * 14.0 + warp * 4.6))
    cyl_sun = np.clip((-eff_cross + 0.20) * 0.68 + 0.38, 0.05, 1.0)
    c_d = np.array([56.0, 48.0, 38.0], dtype=np.float32)
    c_m = np.array([136.0, 124.0, 104.0], dtype=np.float32)
    c_l = np.array([204.0, 192.0, 168.0], dtype=np.float32)
    gt = np.clip(0.50 * grain_ridge + 0.54 * cyl_sun - 0.06, 0.0, 1.0)[..., None]
    rgb = np.where(gt < 0.48, c_d + (c_m - c_d) * (gt / 0.48), c_m + (c_l - c_m) * ((gt - 0.48) / 0.52))

    medt = ndimage.distance_transform_edt(mask).astype(np.float32)
    split_crack = np.clip((0.25 - grain_ridge) * 4.0, 0.0, 0.74) * mask * (medt > 2.5)
    ink = np.maximum(ink, split_crack)

    sea_raw = mask & (medt > 5.0) & (warp > 0.66) & (eff_cross < 0.30)
    sea_moss = keep_largest_components(ndimage.binary_closing(sea_raw, iterations=2), max_count=2, min_area=180)
    synth_moss_overlay(rgb, height, ink, sea_moss, seed=seed + 33, palette="coastal")

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.52, outer_ink_px=2.2, seed=seed)
    return trim_and_fit_rgba(out, max_dim=448, pad_frac=0.04)


def synth_tundra_heather(seed: int, size: int = 300) -> np.ndarray:
    """Synthesize asymmetric wind-hugging subpolar cushion shrub in muted russet-ochre, dusty-lichen & olive-sage (`59849c6f.jpg`)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.48, size * 0.51
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    warp = warped_fbm(size, seed=seed + 61, min_freq=4, max_freq=38, warp_px=12.0)
    stipple_hi = periodic_fbm(size, min_freq=20, max_freq=104, beta=1.30, seed=seed + 79)
    stipple_mid = periodic_fbm(size, min_freq=9, max_freq=48, beta=1.45, seed=seed + 83)

    # Gnarled creeping dwarf-birch woody stems emerging asymmetrically on 4 windward/side spurs (dense 120-pt spline, zero dotted beads!)
    stem_specs = [
        (-2.65, 86.0, 5.6, 0.28),
        (-2.10, 68.0, 4.4, -0.22),
        (0.45, 78.0, 4.8, 0.24),
        (2.45, 64.0, 4.2, -0.26),
    ]
    for bi, (ang0, blen, bw0, bend) in enumerate(stem_specs):
        ts = np.linspace(0.0, 1.0, 120)
        ang = ang0 + bend * np.sin(ts * math.pi * 1.4 + bi)
        bx = (cx - 10.0) + np.cos(ang) * (ts * blen)
        by = (cy - 4.0) + np.sin(ang) * (ts * blen)
        bw = bw0 * np.power(1.0 - ts * 0.72, 1.1) + 1.5
        bdist = np.hypot(xx[..., None] - bx[None, None, :], yy[..., None] - by[None, None, :])
        bm = (bdist / bw[None, None, :]).min(axis=-1) < 1.0
        bedt = ndimage.distance_transform_edt(bm).astype(np.float32)
        bcol = np.array([76.0, 58.0, 40.0], dtype=np.float32) * (0.82 + 0.34 * stipple_mid[..., None])
        rgb = np.where(bm[..., None], bcol, rgb)
        height = np.where(bm, 0.18 + 0.06 * np.clip(bedt / 3.0, 0.0, 1.0), height)
        ink = np.where(bm, np.clip(1.25 - bedt, 0.0, 1.0) * 0.62, ink)
        mask |= bm

    # Asymmetric wind-swept subpolar cushion tufts arranged side-by-side along NW->SE drift (ZERO concentric bullseye rings!)
    mounds = [
        (cx - 42.0, cy - 20.0, 34.0, 26.0, 0.45, "olive_sage"),
        (cx + 36.0, cy + 22.0, 36.0, 25.0, 0.52, "dusty_lichen"),
        (cx - 26.0, cy + 20.0, 31.0, 24.0, -0.35, "russet_ochre"),
        (cx + 22.0, cy - 18.0, 33.0, 25.0, 0.60, "olive_sage"),
        (cx + 48.0, cy - 2.0, 25.0, 20.0, 0.30, "russet_ochre"),
        (cx - 12.0, cy - 6.0, 38.0, 29.0, 0.42, "russet_ochre"),
        (cx + 14.0, cy + 8.0, 35.0, 27.0, 0.48, "olive_sage"),
        (cx - 32.0, cy + 2.0, 26.0, 21.0, 0.20, "dusty_lichen"),
        (cx + 2.0, cy - 24.0, 24.0, 19.0, -0.25, "dusty_lichen"),
    ]
    pal = {
        "russet_ochre": (np.array([62.0, 44.0, 28.0]), np.array([116.0, 82.0, 48.0]), np.array([150.0, 112.0, 68.0])),
        "dusty_lichen": (np.array([66.0, 66.0, 52.0]), np.array([112.0, 110.0, 86.0]), np.array([146.0, 142.0, 114.0])),
        "olive_sage": (np.array([48.0, 56.0, 34.0]), np.array([86.0, 96.0, 58.0]), np.array([118.0, 126.0, 80.0])),
    }
    for mi, (bx, by, rx, ry, rot_a, pkey) in enumerate(mounds):
        cd, cm_col, cl = [c.astype(np.float32) for c in pal[pkey]]
        ca, sa = math.cos(rot_a), math.sin(rot_a)
        ux = (xx - bx) * ca + (yy - by) * sa
        uy = -(xx - bx) * sa + (yy - by) * ca
        d_ell = np.hypot(ux / rx, uy / ry)
        ang = np.arctan2(uy, ux)
        ruffle = (
            0.88
            + 0.06 * np.cos(ang * 9.0 + mi * 1.7)
            + 0.05 * np.cos(ang * 17.0 - mi * 1.1)
            + 0.22 * (warp - 0.5)
            + 0.08 * (stipple_hi - 0.5)
        )
        cm = d_ell < ruffle
        sh = (np.hypot((ux - 4.0) / rx, (uy - 4.5) / ry) < ruffle * 1.04) & mask & (~cm)
        rgb = np.where(sh[..., None], rgb * 0.72, rgb)

        cedt = ndimage.distance_transform_edt(cm).astype(np.float32)
        dome = np.sqrt(np.clip(1.0 - (d_ell / np.maximum(ruffle, 0.1)) ** 2, 0.0, 1.0))
        nw_m = np.clip((-(xx - bx) - (yy - by)) / (max(rx, ry) * 1.55) * 0.5 + 0.5, 0.0, 1.0)
        tuft_mix = 0.52 * stipple_hi + 0.48 * stipple_mid
        ch = 0.28 + 0.36 * dome + 0.16 * tuft_mix
        tone = np.clip(0.42 * nw_m + 0.28 * dome + 0.36 * (tuft_mix - 0.36), 0.0, 1.0)[..., None]
        ccol = np.where(
            tone < 0.5,
            cd + (cm_col - cd) * (tone * 2.0),
            cm_col + (cl - cm_col) * ((tone - 0.5) * 2.0),
        )
        # Subtle dry sedge / pale lichen tips on windward tufts
        fleck = (stipple_hi > 0.82) & (stipple_mid > 0.54) & (cedt > 2.5)
        ccol = np.where(fleck[..., None], ccol * 0.58 + np.array([168.0, 158.0, 126.0], dtype=np.float32) * 0.42, ccol)
        crev = np.clip((0.30 - tuft_mix) * 2.5, 0.0, 0.44)[..., None]
        ccol *= 1.0 - crev
        c_ink = np.maximum(np.clip(1.5 - cedt, 0.0, 1.0) * cm * 0.58, np.clip((0.18 - stipple_hi) * 2.8, 0.0, 0.34) * cm)
        rgb = np.where(cm[..., None], ccol, rgb)
        height = np.where(cm, ch, height)
        ink = np.where(cm, c_ink, ink)
        mask |= cm

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.34, outer_ink_px=1.5, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_woodland_bush(seed: int, style: str = "golden_amber", size: int = 300) -> np.ndarray:
    """Synthesize botanical compound-leaf woodland bush in golden-amber/russet or emerald-olive (`342360ca.jpg`)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.50, size * 0.50
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine_grain = periodic_fbm(size, min_freq=10, max_freq=56, beta=1.45, seed=seed + 37)

    if style == "golden_amber":
        c_deep = np.array([58.0, 35.0, 18.0], dtype=np.float32)
        c_mid = np.array([116.0, 66.0, 24.0], dtype=np.float32)
        c_bright = np.array([168.0, 108.0, 34.0], dtype=np.float32)
        c_sun = np.array([210.0, 154.0, 50.0], dtype=np.float32)
    else:
        c_deep = np.array([24.0, 46.0, 24.0], dtype=np.float32)
        c_mid = np.array([48.0, 78.0, 32.0], dtype=np.float32)
        c_bright = np.array([80.0, 112.0, 42.0], dtype=np.float32)
        c_sun = np.array([120.0, 146.0, 54.0], dtype=np.float32)

    # 7 asymmetric compact shrub cushions (back/SE to front/NW; no pre-leaf circles that could poke out!)
    bough_centers = [
        (cx + 34.0, cy + 24.0, 44.0, 0.42),
        (cx - 32.0, cy + 28.0, 40.0, 0.48),
        (cx + 38.0, cy - 16.0, 42.0, 0.55),
        (cx - 38.0, cy - 14.0, 44.0, 0.62),
        (cx + 4.0, cy + 26.0, 42.0, 0.58),
        (cx + 6.0, cy - 26.0, 40.0, 0.72),
        (cx - 4.0, cy - 2.0, 50.0, 0.92),
    ]

    # ~168 overlapping compound leaf-sprays radiating around the 7 shrub cushions
    branchlets: list[tuple[float, float, float, float, float, float, float, float]] = []
    for bcx, bcy, brad, b_elev in bough_centers:
        for _ in range(24):
            r_frac = float(np.power(rng.uniform(0.0, 0.88), 0.65))
            loc_a = float(rng.uniform(0.0, 2.0 * math.pi))
            lx_p = bcx + math.cos(loc_a) * brad * r_frac
            ly_p = bcy + math.sin(loc_a) * brad * r_frac
            if not (24.0 <= lx_p <= size - 24.0 and 24.0 <= ly_p <= size - 24.0):
                continue
            grow_ang = math.atan2(ly_p - cy, lx_p - cx) + float(rng.uniform(-0.62, 0.62))
            blen = float(rng.uniform(19.0, 31.0))
            bwid = blen * 0.50
            dome_h = math.sqrt(max(0.0, 1.0 - min(r_frac, 1.0) ** 2))
            loc_nw = float(np.clip((-(lx_p - bcx) - (ly_p - bcy)) / max(brad * 1.35, 1.0) * 0.5 + 0.5, 0.0, 1.0))
            glob_nw = float(np.clip((-(lx_p - cx) - (ly_p - cy)) / (size * 0.54) * 0.5 + 0.5, 0.0, 1.0))
            z_sort = 0.48 * b_elev + 0.30 * dome_h + 0.14 * loc_nw + float(rng.uniform(-0.08, 0.08))
            light_val = float(
                np.clip(
                    0.06 + 0.24 * b_elev + 0.18 * dome_h + 0.24 * loc_nw + 0.28 * glob_nw + rng.uniform(-0.08, 0.08),
                    0.02,
                    0.98,
                )
            )
            branchlets.append((z_sort, lx_p, ly_p, grow_ang, blen, bwid, light_val, float(rng.uniform(0.0, 2.0 * math.pi))))

    branchlets.sort(key=lambda item: item[0])

    for z_s, ox, oy, gang, blen, bwid, lval, ph in branchlets:
        pad = int(math.ceil(blen * 0.74)) + 4
        y0, y1 = max(0, int(oy) - pad), min(size, int(oy) + pad + 1)
        x0, x1 = max(0, int(ox) - pad), min(size, int(ox) + pad + 1)
        ca, sa = math.cos(gang), math.sin(gang)
        dx = xx[y0:y1, x0:x1] - ox
        dy = yy[y0:y1, x0:x1] - oy
        u = (dx * ca + dy * sa) / blen + 0.5
        v = -dx * sa + dy * ca
        u_swept = u - 0.22 * (np.abs(v) / max(bwid, 1.0))
        in_u = (u > 0.0) & (u < 1.02)
        env = bwid * (np.maximum(np.sin(np.clip(u, 0.0, 1.0) * math.pi), 0.0) ** 0.78)
        lobe = 0.32 + 0.68 * np.sqrt(np.clip(0.5 + 0.5 * np.cos(u_swept * 2.0 * math.pi * 3.0 + ph * 0.2), 0.0, 1.0))
        tip_cap = bwid * 0.42 * np.sqrt(np.clip(1.0 - ((u - 0.86) / 0.16) ** 2, 0.0, 1.0))
        reach = np.maximum(env * lobe, tip_cap) * (0.90 + 0.18 * fine_grain[y0:y1, x0:x1])
        lmask = in_u & (np.abs(v) < reach)
        if not lmask.any():
            continue

        sh_dx = dx - 3.0
        sh_dy = dy - 3.4
        sh_u = (sh_dx * ca + sh_dy * sa) / blen + 0.5
        sh_v = -sh_dx * sa + sh_dy * ca
        sh_m = (sh_u > 0.0) & (sh_u < 1.02) & (np.abs(sh_v) < reach * 1.12) & (~lmask) & mask[y0:y1, x0:x1]
        rgb[y0:y1, x0:x1] = np.where(sh_m[..., None], rgb[y0:y1, x0:x1] * 0.46 + c_deep * 0.54, rgb[y0:y1, x0:x1])

        blade_sun = np.clip((-dx - dy) / max(blen * 0.9, 1.0) * 0.36 + 0.50, 0.12, 0.94)
        tip_bright = np.clip(u * 0.90 + 0.14, 0.18, 1.04)
        vein_dip = 1.0 - 0.16 * np.exp(-((v / 1.4) ** 2))
        px_t = np.clip(
            (lval - 0.44) * 1.22
            + 0.46
            + 0.20 * (tip_bright - 0.55)
            + 0.20 * (blade_sun - 0.50)
            + 0.12 * (fine_grain[y0:y1, x0:x1] - 0.5),
            0.0,
            1.0,
        )[..., None] * vein_dip[..., None]

        lcol = np.where(
            px_t < 0.34,
            c_deep + (c_mid - c_deep) * (px_t / 0.34),
            np.where(
                px_t < 0.68,
                c_mid + (c_bright - c_mid) * ((px_t - 0.34) / 0.34),
                c_bright + (c_sun - c_bright) * ((px_t - 0.68) / 0.32),
            ),
        )
        ledt = ndimage.distance_transform_edt(lmask).astype(np.float32)
        rim = (ledt <= 1.25) & lmask
        se_px = np.clip((dx + dy) / max(blen, 1.0) * 0.5 + 0.55, 0.20, 0.90)
        l_ink = rim.astype(np.float32) * (0.20 + 0.30 * se_px)

        rgb[y0:y1, x0:x1] = np.where(lmask[..., None], lcol, rgb[y0:y1, x0:x1])
        lh = 0.26 + 0.56 * np.clip(z_s, 0.0, 1.1) + 0.08 * np.clip(ledt / 3.5, 0.0, 1.0)
        height[y0:y1, x0:x1] = np.where(lmask, lh, height[y0:y1, x0:x1])
        ink[y0:y1, x0:x1] = np.where(lmask, l_ink, ink[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] |= lmask

    yy_d, xx_d = np.ogrid[-3:4, -3:4]
    filled_b = ndimage.binary_fill_holes(ndimage.binary_closing(mask, structure=(xx_d * xx_d + yy_d * yy_d) <= 9))
    interior_b = ndimage.binary_erosion(filled_b, iterations=2) & (~mask)
    rgb = np.where(interior_b[..., None], c_deep * (0.94 + 0.14 * fine_grain[..., None]), rgb)
    height = np.where(interior_b, 0.22, height)
    mask |= interior_b

    if style == "golden_amber":
        # Tucked russet-crimson berry clusters on 5 inner leaf sprays
        for _ in range(5):
            bx = float(rng.uniform(size * 0.32, size * 0.68))
            by = float(rng.uniform(size * 0.32, size * 0.68))
            if not mask[int(by), int(bx)]:
                continue
            for ox_b, oy_b in [(0.0, 0.0), (4.2, 2.0), (-3.0, 3.8)]:
                bd = np.hypot(xx - (bx + ox_b), yy - (by + oy_b))
                bmask = bd < 3.4
                bcol = np.array([156.0, 44.0, 26.0], dtype=np.float32) + np.clip(2.6 - bd, 0.0, 2.6)[..., None] * 14.0
                rgb = np.where(bmask[..., None], bcol, rgb)
                height = np.where(bmask, 0.86, height)
                ink = np.where((bd >= 2.5) & (bd < 3.8), 0.72, ink)

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.22, outer_ink_px=1.5, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_moss_pillow_decal(seed: int, size: int = 256) -> np.ndarray:
    """Synthesize lumpy woodland moss pillow cluster with small grey stones (matching reference path edge)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    warp = warped_fbm(size, seed=seed + 3, min_freq=5, max_freq=48, warp_px=9.0)

    # 2 small tucked slate stones first
    for sx, sy, sr in [(size * 0.34, size * 0.36, 22.0), (size * 0.68, size * 0.62, 18.0)]:
        d = np.hypot(xx - sx, yy - sy) + (warp - 0.5) * 8.0
        sm = d < sr
        sedt = ndimage.distance_transform_edt(sm).astype(np.float32)
        rgb = np.where(sm[..., None], np.array([112.0, 114.0, 108.0], dtype=np.float32) * (0.85 + 0.3 * warp[..., None]), rgb)
        height = np.where(sm, 0.36 + 0.15 * np.clip(sedt / 8.0, 0.0, 1.0), height)
        ink = np.where(sm, np.clip(1.8 - sedt, 0.0, 1.0) * 0.85, ink)
        mask |= sm

    # 5 plump moss pillows
    pillows = [
        (size * 0.46, size * 0.52, 42.0),
        (size * 0.64, size * 0.42, 32.0),
        (size * 0.30, size * 0.58, 29.0),
        (size * 0.54, size * 0.68, 26.0),
        (size * 0.40, size * 0.32, 22.0),
    ]
    for px, py, pr in pillows:
        dx, dy = xx - px, yy - py
        ang = np.arctan2(dy, dx)
        eff = pr * (0.88 + 0.12 * np.cos(ang * 6.0 + px) + 0.22 * (warp - 0.5))
        pm = np.hypot(dx, dy) < eff
        synth_moss_overlay(rgb, height, ink, pm, seed=seed + int(px), palette="woodland")
        mask |= pm

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.38, outer_ink_px=1.8, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_forgetmenot_decal(seed: int, size: int = 224) -> np.ndarray:
    """Synthesize subtle woodland forget-me-not blue wildflower cluster (matching reference bottom-right)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)

    # Dark olive basal leaves
    for _ in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(10.0, 56.0)
        lx = size * 0.5 + math.cos(ang) * dist
        ly = size * 0.5 + math.sin(ang) * dist
        ca, sa = math.cos(ang), math.sin(ang)
        ux = (xx - lx) * ca + (yy - ly) * sa
        uy = -(xx - lx) * sa + (yy - ly) * ca
        lm = ((ux / 18.0) ** 2 + (uy / 9.0) ** 2) < 1.0
        ledt = ndimage.distance_transform_edt(lm).astype(np.float32)
        rgb = np.where(lm[..., None], np.array([54.0, 82.0, 38.0], dtype=np.float32), rgb)
        height = np.where(lm, 0.28, height)
        ink = np.where(lm, np.clip(1.4 - ledt, 0.0, 1.0) * 0.72, ink)
        mask |= lm

    # 9 small sky-blue 5-petal blossoms
    for _ in range(9):
        fx = size * 0.5 + rng.uniform(-48.0, 48.0)
        fy = size * 0.5 + rng.uniform(-48.0, 48.0)
        dx, dy = xx - fx, yy - fy
        fd = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) + rng.uniform(0, 2 * math.pi)
        pr = 7.8 * (0.72 + 0.30 * np.cos(ang * 5.0))
        fm = fd < pr
        fcol = np.where(
            (fd < 2.6)[..., None],
            np.array([234.0, 202.0, 84.0], dtype=np.float32),
            np.array([108.0, 152.0, 204.0], dtype=np.float32),
        )
        fedt = ndimage.distance_transform_edt(fm).astype(np.float32)
        rgb = np.where(fm[..., None], fcol, rgb)
        height = np.where(fm, 0.62, height)
        ink = np.where(fm, np.clip(1.3 - fedt, 0.0, 1.0) * 0.78, ink)
        mask |= fm

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.28, outer_ink_px=1.4, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)


def synth_mushroom_cluster(seed: int, red_caps: bool = True, size: int = 240) -> np.ndarray:
    """Synthesize top-down woodland mushroom / toadstool cluster in muted earthy woodland crimson."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine = periodic_fbm(size, min_freq=6, max_freq=48, seed=seed + 15)

    # Basal moss cushion
    bm = np.hypot(xx - size * 0.5, yy - size * 0.5) < 46.0 + (fine - 0.5) * 18.0
    synth_moss_overlay(rgb, height, ink, bm, seed=seed + 2, palette="woodland")
    mask |= bm

    caps = [
        (size * 0.44, size * 0.46, 26.0),
        (size * 0.64, size * 0.54, 19.5),
        (size * 0.35, size * 0.63, 15.0),
        (size * 0.56, size * 0.33, 13.0),
    ]
    for cx, cy, cr in caps:
        dx, dy = xx - cx, yy - cy
        d = np.hypot(dx, dy) + (fine - 0.5) * 3.0
        cm = d < cr
        sh = (np.hypot(dx - 3.5, dy - 4.0) < cr * 1.05) & mask & (~cm)
        rgb = np.where(sh[..., None], rgb * 0.68, rgb)
        cedt = ndimage.distance_transform_edt(cm).astype(np.float32)
        dome = np.sqrt(np.clip(1.0 - (d / cr) ** 2, 0.0, 1.0))
        nw_c = np.clip((-dx - dy) / (cr * 1.6) * 0.5 + 0.5, 0.0, 1.0)
        if red_caps:
            # Muted earthy woodland russet-crimson (`#5C1E16` shadow -> `#943626` sunlit NW cap)
            tone_m = np.clip(0.55 * nw_c + 0.45 * dome, 0.0, 1.0)[..., None]
            ccol = np.array([82.0, 26.0, 19.0], dtype=np.float32) + tone_m * np.array([62.0, 28.0, 18.0])
            n_warts = max(2, int(cr * 0.20))
            for _ in range(n_warts):
                wa = rng.uniform(0, 2 * math.pi)
                wr = rng.uniform(0.16, 0.68) * cr
                wx, wy = cx + math.cos(wa) * wr, cy + math.sin(wa) * wr
                wrad = rng.uniform(1.2, max(1.8, cr * 0.11))
                sp = (np.hypot(xx - wx, yy - wy) + (fine - 0.5) * 1.2) < wrad
                wart_col = np.array([194.0, 176.0, 144.0], dtype=np.float32) * (0.78 + 0.22 * nw_c[..., None])
                ccol = np.where((sp & cm & (cedt > 2.5))[..., None], ccol * 0.25 + wart_col * 0.75, ccol)
        else:
            ccol = np.array([78.0, 52.0, 32.0], dtype=np.float32) + dome[..., None] * np.array([64.0, 48.0, 28.0]) + (fine[..., None] - 0.5) * 16.0

        rgb = np.where(cm[..., None], ccol, rgb)
        height = np.where(cm, 0.45 + 0.42 * dome, height)
        ink = np.where(cm, np.clip(1.8 - cedt, 0.0, 1.0) * 0.85, ink)
        mask |= cm

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.42, outer_ink_px=1.7, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)


def synth_scatter_decal(seed: int, kind: str, size: int = 256) -> np.ndarray:
    """Synthesize leaf_litter, pine_cones, coastal_shells, or snowdrift decals."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    fine = periodic_fbm(size, min_freq=6, max_freq=64, seed=seed + 71)

    if kind == "leaf_litter":
        leaf_cols = [
            np.array([128.0, 78.0, 38.0]),
            np.array([154.0, 104.0, 44.0]),
            np.array([98.0, 62.0, 34.0]),
            np.array([112.0, 96.0, 42.0]),
        ]
        for i in range(26):
            lx = size * 0.5 + rng.uniform(-76.0, 76.0)
            ly = size * 0.5 + rng.uniform(-76.0, 76.0)
            if math.hypot(lx - size * 0.5, ly - size * 0.5) > 84.0:
                continue
            ang = rng.uniform(0, 2 * math.pi)
            ca, sa = math.cos(ang), math.sin(ang)
            ux = (xx - lx) * ca + (yy - ly) * sa
            uy = -(xx - lx) * sa + (yy - ly) * ca
            lr = rng.uniform(11.0, 18.0)
            # Pointed oak/beech leaf silhouette
            t = ux / lr
            lw = lr * 0.48 * np.cos(np.clip(t, -1.0, 1.0) * math.pi * 0.5) * (0.85 + 0.2 * np.cos(t * 9.0))
            lm = (np.abs(t) < 1.0) & (np.abs(uy) < lw)
            ledt = ndimage.distance_transform_edt(lm).astype(np.float32)
            col = leaf_cols[i % len(leaf_cols)].astype(np.float32) * (0.85 + 0.3 * fine[..., None])
            rgb = np.where(lm[..., None], col, rgb)
            height = np.where(lm, 0.25 + 0.01 * i, height)
            ink = np.where(lm, np.clip(1.3 - ledt, 0.0, 1.0) * 0.72, ink)
            mask |= lm

    elif kind == "pine_cones":
        # Soft bed of fine fallen russet pine needle clusters + small twigs
        needle_pad = warped_fbm(size, seed=seed + 12, min_freq=5, max_freq=36, warp_px=12.0)
        rad0 = np.hypot(xx - size * 0.5, yy - size * 0.5)
        nbed = (rad0 < 58.0 + (needle_pad - 0.5) * 26.0) & (needle_pad > 0.42)
        nbed = ndimage.binary_closing(nbed, iterations=1)
        needle_tex = periodic_fbm(size, min_freq=18, max_freq=110, anisotropy=(3.0, 0.8), angle_rad=0.7, seed=seed + 18)
        rgb = np.where(nbed[..., None], np.array([86.0, 58.0, 34.0], dtype=np.float32) + needle_tex[..., None] * np.array([42.0, 28.0, 14.0]), rgb)
        height = np.where(nbed, 0.18 + 0.08 * needle_tex, height)
        mask |= nbed

        # 5 oval pinecones built from overlapping woody diamond bracts (no pinwheel spirals!)
        cones = [
            (108.0, 114.0, 19.0, 14.0, 0.4),
            (148.0, 128.0, 17.0, 12.5, -0.7),
            (122.0, 150.0, 16.0, 12.0, 1.2),
            (94.0, 140.0, 14.5, 11.0, 2.1),
            (140.0, 98.0, 14.0, 10.5, -1.5),
        ]
        for cx, cy, rx, ry, cang in cones:
            ca, sa = math.cos(cang), math.sin(cang)
            ux = (xx - cx) * ca + (yy - cy) * sa
            uy = -(xx - cx) * sa + (yy - cy) * ca
            d2 = (ux / rx) ** 2 + (uy / ry) ** 2
            # Overlapping bract diamond grid along cone axis
            bract = np.abs(np.sin(ux * 0.42) * np.cos(uy * 0.48))
            cm = d2 < (0.92 + 0.14 * bract)
            cedt = ndimage.distance_transform_edt(cm).astype(np.float32)
            dome = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
            ccol = np.array([64.0, 40.0, 24.0], dtype=np.float32) + np.clip(0.55 * bract + 0.45 * dome, 0.0, 1.0)[..., None] * np.array([72.0, 48.0, 26.0])
            rgb = np.where(cm[..., None], ccol, rgb)
            height = np.where(cm, 0.44 + 0.32 * dome + 0.08 * bract, height)
            ink = np.where(cm, np.maximum(np.clip(1.6 - cedt, 0.0, 1.0) * 0.86, np.clip((0.18 - bract) * 3.5, 0.0, 0.55)), ink)
            mask |= cm

    elif kind == "coastal_shells":
        items_s = [
            (104, 112, 18.0, "scallop", 0.5, np.array([216.0, 198.0, 172.0])),
            (146, 122, 14.5, "scallop", -1.1, np.array([198.0, 174.0, 150.0])),
            (122, 148, 15.5, "star", 0.3, np.array([162.0, 118.0, 90.0])),
            (134, 94, 11.5, "pebble", 0.0, np.array([118.0, 122.0, 120.0])),
            (96, 140, 12.5, "pebble", 0.0, np.array([148.0, 140.0, 124.0])),
            (118, 124, 8.5, "pebble", 0.0, np.array([94.0, 98.0, 98.0])),
        ]
        for sx, sy, sr, stype, sang, scol in items_s:
            dx, dy = xx - sx + (fine - 0.5) * 2.2, yy - sy + (fine - 0.5) * 2.2
            d = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx) - sang
            if stype == "scallop":
                ribs = 0.5 + 0.5 * np.cos(ang * 9.0)
                fan = sr * (0.72 + 0.28 * np.cos(ang) + 0.06 * ribs)
                sm = d < fan
                col = scol.astype(np.float32) * (0.80 + 0.24 * ribs[..., None])
            elif stype == "star":
                # Gently curved organic sea-star arms
                ang_c = ang + 0.18 * (d / sr)
                arm = sr * (0.38 + 0.62 * np.power(0.5 + 0.5 * np.cos(ang_c * 5.0), 1.8))
                sm = d < arm
                col = scol.astype(np.float32) * (0.84 + 0.24 * fine[..., None])
            else:
                sm = d < sr * (0.88 + 0.20 * fine)
                col = scol.astype(np.float32) * (0.84 + 0.26 * fine[..., None])
            sedt = ndimage.distance_transform_edt(sm).astype(np.float32)
            rgb = np.where(sm[..., None], col, rgb)
            height = np.where(sm, 0.40 + 0.24 * np.clip(sedt / 6.0, 0.0, 1.0), height)
            ink = np.where(sm, np.clip(1.5 - sedt, 0.0, 1.0) * 0.80, ink)
            mask |= sm

    elif kind == "snowdrift":
        # Broad, feathered, translucent wind-swept snowbank swell aligned to prevailing NW->SE wind & sun!
        warp = warped_fbm(size, seed=seed + 9, min_freq=2, max_freq=9, warp_px=20.0)
        ripples = periodic_fbm(size, min_freq=5, max_freq=22, beta=1.60, anisotropy=(3.2, 0.80), angle_rad=0.78, seed=seed + 31)
        # Crest runs SW-to-NE (`along`), windward gentle slope on NW (`across < 0`), soft leeward shadow on SE (`across > 0`)
        rx = xx - size * 0.5
        ry = yy - size * 0.5
        along = (-rx * 0.7071 + ry * 0.7071) / (size * 0.43)
        across = (rx * 0.7071 + ry * 0.7071) / (size * 0.31)
        d = np.hypot(along, across) + (warp - 0.5) * 0.28
        mask = d < 1.0
        edt = ndimage.distance_transform_edt(mask).astype(np.float32)

        crest_line = across - 0.10 * np.sin(along * 2.4 + 0.3) - 0.12 * (warp - 0.5)
        sun_swell = np.exp(-0.5 * ((crest_line + 0.22) / 0.30) ** 2)
        lee_fade = np.exp(-0.5 * ((crest_line - 0.20) / 0.28) ** 2) * np.clip((crest_line + 0.06) / 0.22, 0.0, 1.0)
        sun_mix = np.clip(sun_swell, 0.0, 1.0)[..., None]
        lee_mix = np.clip(lee_fade, 0.0, 1.0)[..., None]

        c_base = np.array([228.0, 236.0, 246.0], dtype=np.float32)
        c_sun = np.array([250.0, 249.0, 245.0], dtype=np.float32)
        c_lee = np.array([154.0, 180.0, 214.0], dtype=np.float32)
        rgb = c_base * (1.0 - sun_mix) + c_sun * sun_mix
        rgb = rgb * (1.0 - lee_mix * 0.78) + c_lee * (lee_mix * 0.78)
        rgb = np.clip(rgb + (ripples[..., None] - 0.5) * 12.0, 0.0, 255.0)

        # Wide feathered taper with translucent max alpha ~ 0.33 (zero hard blue worm outline!)
        feather = np.sin(np.clip(edt / 44.0, 0.0, 1.0) * (math.pi * 0.5)) ** 1.65
        ridge_weight = 0.14 + 0.19 * np.maximum(lee_mix[..., 0], sun_mix[..., 0] * 0.72)
        soft_a = feather * ridge_weight * (0.90 + 0.10 * ripples)
        rgba = np.concatenate([rgb, np.clip(soft_a * 255.0, 0.0, 255.0)[..., None]], axis=-1).astype(np.uint8)
        return decontaminate_rgba(trim_and_fit_rgba(rgba, max_dim=size, pad_frac=0.04), alpha_cutoff=2)

    elif kind == "ice_fractured":
        warp = warped_fbm(size, seed=seed + 17, min_freq=2, max_freq=10, warp_px=18.0)
        cryst = periodic_fbm(size, min_freq=6, max_freq=28, beta=1.60, seed=seed + 41)
        dx = (xx - size * 0.5) / 106.0
        dy = (yy - size * 0.5) / 84.0
        ang = np.arctan2(dy, dx)
        r_ell = np.hypot(dx, dy) / (0.86 + 0.12 * np.cos(ang * 3.0 + 0.7) + 0.24 * (warp - 0.5))
        # Wide cosine radial feather from center out to r_ell=1.0 so there is ZERO stamped disc edge!
        radial_feather = np.power(0.5 + 0.5 * np.cos(np.clip(r_ell, 0.0, 1.0) * math.pi), 1.65)

        # Delicate branching glacier-blue ice veins (Voronoi fracture joints, not closed worms!)
        pts = [
            (size * (0.5 + 0.34 * math.cos(i * 1.15 + 0.3)), size * (0.5 + 0.30 * math.sin(i * 1.35 + 0.8)))
            for i in range(9)
        ] + [(size * 0.48, size * 0.51), (size * 0.36, size * 0.44), (size * 0.62, size * 0.56)]
        wx_i = xx + (warp - 0.5) * 20.0
        wy_i = yy + (cryst - 0.5) * 16.0
        dists = np.stack([np.hypot(wx_i - px_i, wy_i - py_i) for px_i, py_i in pts], axis=-1)
        s_dists = np.sort(dists, axis=-1)
        vein_gap = s_dists[..., 1] - s_dists[..., 0]
        vein_sh = np.exp(-0.5 * (vein_gap / 2.2) ** 2)
        vein_hi = np.exp(-0.5 * ((vein_gap - 3.6) / 2.0) ** 2) * 0.85

        glaze = np.array([204.0, 226.0, 245.0], dtype=np.float32) + (cryst[..., None] - 0.5) * 14.0
        rgb = glaze * (1.0 - vein_hi[..., None] * 0.82) + np.array([248.0, 252.0, 255.0], dtype=np.float32) * (vein_hi[..., None] * 0.82)
        rgb = rgb * (1.0 - vein_sh[..., None] * 0.78) + np.array([142.0, 180.0, 218.0], dtype=np.float32) * (vein_sh[..., None] * 0.78)

        # Delicate translucent glaze (`max alpha ~ 0.195`): veins carry ~0.19 alpha, interior glaze ~0.06, outer edge -> 0.0!
        vein_w = np.maximum(vein_sh, vein_hi * 0.75)
        ice_a = radial_feather * (0.055 + 0.140 * vein_w)
        rgba = np.concatenate([np.clip(rgb, 0, 255), np.clip(ice_a * 255.0, 0, 255)[..., None]], axis=-1).astype(np.uint8)
        return decontaminate_rgba(trim_and_fit_rgba(rgba, max_dim=size, pad_frac=0.04), alpha_cutoff=2)

    elif kind in ("cobbles_tan", "cobbles_slate"):
        # Tightly nestled, overlapping 3-stone weathered cobble cluster (1 medium faceted cobble + 2 tucked satellites, ZERO pawprint dots!)
        warp_c = warped_fbm(size, seed=seed + 29, min_freq=3, max_freq=18, warp_px=10.0)
        grain_c = periodic_fbm(size, min_freq=10, max_freq=48, beta=1.45, seed=seed + 53)
        is_tan = kind == "cobbles_tan"
        c_sh = np.array([108.0, 84.0, 58.0] if is_tan else [68.0, 74.0, 82.0], dtype=np.float32)
        c_mid = np.array([162.0, 132.0, 96.0] if is_tan else [106.0, 112.0, 120.0], dtype=np.float32)
        c_sun = np.array([208.0, 180.0, 138.0] if is_tan else [146.0, 152.0, 160.0], dtype=np.float32)
        # Asymmetric nestled 3-cobble rock cluster (1 primary faceted stone + 2 offset satellites, smooth AO, ZERO pawprint!)
        stones = [
            (size * 0.61, size * 0.47, 25.0, 19.0, 0.42, 0.42),
            (size * 0.52, size * 0.60, 19.0, 15.0, -0.55, 0.36),
            (size * 0.43, size * 0.48, 39.0, 29.0, -0.34, 0.56),
        ]
        for si, (sx, sy, rx, ry, sang, base_h) in enumerate(stones):
            ca, sa = math.cos(sang), math.sin(sang)
            ux = (xx - sx) * ca + (yy - sy) * sa
            uy = -(xx - sx) * sa + (yy - sy) * ca
            ang = np.arctan2(uy, ux)
            facet = 0.89 + 0.08 * np.cos(ang * 4.0 + si * 1.3) + 0.05 * np.cos(ang * 6.0 - si) + 0.14 * (warp_c - 0.5)
            d_ell = np.hypot(ux / rx, uy / ry)
            sm = d_ell < facet
            # Smooth feathered contact AO cast onto underlying nestled satellite cobbles
            d_sh = np.hypot((ux - 3.0) / rx, (uy - 3.5) / ry)
            sh_w = np.clip((facet * 1.15 - d_sh) / 0.18, 0.0, 1.0) * mask * (~sm)
            rgb = rgb * (1.0 - 0.34 * sh_w[..., None]) + c_sh * (0.34 * sh_w[..., None])

            sedt = ndimage.distance_transform_edt(sm).astype(np.float32)
            dome = np.sqrt(np.clip(1.0 - (d_ell / np.maximum(facet, 0.1)) ** 2, 0.0, 1.0))
            nw_s = np.clip((-(xx - sx) - (yy - sy)) / (max(rx, ry) * 1.45) * 0.5 + 0.5, 0.0, 1.0)
            ridge = 1.0 - 0.12 * np.exp(-(((ux * 0.35 + uy * 0.65) / 5.5) ** 2))
            tone = np.clip(0.48 * nw_s + 0.30 * dome + 0.16 * (grain_c - 0.45) + 0.12 * (fine - 0.45), 0.0, 1.0)[..., None] * ridge[..., None]
            scol = np.where(tone < 0.5, c_sh + (c_mid - c_sh) * (tone * 2.0), c_mid + (c_sun - c_mid) * ((tone - 0.5) * 2.0))
            seam_ink = np.clip(1.8 - sedt, 0.0, 1.0) * sm * mask * 0.55
            rgb = np.where(sm[..., None], scol, rgb)
            height = np.where(sm, base_h + 0.34 * dome, height)
            ink = np.where(sm, np.maximum(seam_ink, np.clip(1.2 - sedt, 0.0, 1.0) * 0.34), ink)
            mask |= sm
        out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.30, outer_ink_px=1.0, seed=seed)
        return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.36, outer_ink_px=1.5, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)


# ---------------------------------------------------------------------------
# Seamless Painterly Ground Palette Builder (`512x512` RGBA8)
# ---------------------------------------------------------------------------


def toroidal_voronoi_rock_facets(
    n: int,
    n_cells: int,
    seed: int,
    warp_x: np.ndarray,
    warp_y: np.ndarray,
    angle_rad: float = -0.46,
    stretch: float = 1.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 100% wrap-seamless polygonal stone facet lighting & angular joint gap `(facet_lit, joint_gap)`."""
    rng = np.random.default_rng(seed)
    pts_x = rng.uniform(0.0, float(n), size=n_cells).astype(np.float32)
    pts_y = rng.uniform(0.0, float(n), size=n_cells).astype(np.float32)
    # Per-facet planar normal tilt + mineral tone variation
    tilt_lit = rng.uniform(-1.0, 1.0, size=n_cells).astype(np.float32)

    yy, xx = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    qx = (xx + warp_x) % float(n)
    qy = (yy + warp_y) % float(n)
    half = float(n) * 0.5
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)

    d1 = np.full((n, n), 1e9, dtype=np.float32)
    d2 = np.full((n, n), 1e9, dtype=np.float32)
    best_idx = np.zeros((n, n), dtype=np.int32)

    batch = 48
    for i0 in range(0, n_cells, batch):
        i1 = min(n_cells, i0 + batch)
        dx = (qx[..., None] - pts_x[None, None, i0:i1] + half) % float(n) - half
        dy = (qy[..., None] - pts_y[None, None, i0:i1] + half) % float(n) - half
        ux = (dx * ca + dy * sa) / stretch
        uy = -dx * sa + dy * ca
        dist = np.hypot(ux, uy)

        for k_loc in range(i1 - i0):
            dk = dist[..., k_loc]
            closer1 = dk < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dk))
            best_idx = np.where(closer1, i0 + k_loc, best_idx)
            d1 = np.where(closer1, dk, d1)

    facet_lit = tilt_lit[best_idx]
    joint_gap = np.maximum(d2 - d1, 0.0)
    return facet_lit, joint_gap


def build_seamless_palette_texture(
    kind: str,
    seed: int,
    base_tex_a: np.ndarray | None = None,
    base_tex_b: np.ndarray | None = None,
) -> Image.Image:
    """Build a 100% wrap-seamless 512x512 RGBA8 hand-painted ground wash with material-appropriate tactile brushwork."""
    n = PALETTE_SIZE
    f_macro = warped_fbm(n, seed=seed + 1, min_freq=2, max_freq=6, warp_px=28.0)
    f_med = warped_fbm(n, seed=seed + 2, min_freq=3, max_freq=10, warp_px=18.0)
    f_brush = periodic_fbm(n, min_freq=4, max_freq=12, beta=1.80, seed=seed + 3)
    f_blade = periodic_fbm(
        n, min_freq=4, max_freq=14, beta=1.80, anisotropy=(1.9, 0.85), angle_rad=0.52, seed=seed + 4
    )

    presets: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], float]] = {
        # (shadow_rgb, mid_rgb, highlight_rgb, warehouse_wash_gain)
        "grass_lush": ((54, 78, 29), (82, 108, 40), (114, 136, 52), 0.36),
        "grass_clover": ((50, 74, 28), (78, 104, 38), (110, 132, 50), 0.34),
        "grass_meadow": ((60, 82, 31), (90, 112, 43), (122, 140, 56), 0.36),
        "grass_forest": ((48, 70, 28), (76, 98, 38), (108, 128, 50), 0.34),
        "grass_dry": ((96, 88, 46), (128, 116, 62), (158, 142, 78), 0.36),
        "grass_savanna": ((102, 86, 42), (136, 116, 56), (166, 142, 74), 0.36),
        "grass_cold": ((88, 95, 68), (108, 115, 83), (128, 134, 99), 0.28),
        "tundra": ((104, 102, 71), (125, 123, 86), (145, 142, 103), 0.28),
        "tundra_lichen": ((116, 108, 80), (139, 130, 98), (158, 149, 116), 0.28),
        "forest_floor": ((42, 44, 24), (72, 68, 36), (106, 94, 48), 0.36),
        "forest_floor_moss": ((36, 52, 24), (66, 86, 35), (98, 116, 48), 0.36),
        "forest_floor_pine": ((44, 38, 24), (76, 62, 36), (110, 88, 48), 0.36),
        "swamp": ((30, 50, 41), (43, 68, 55), (56, 84, 68), 0.12),
        "mud": ((42, 38, 28), (62, 55, 40), (84, 74, 54), 0.30),
        "dirt": ((86, 66, 45), (116, 90, 62), (146, 116, 82), 0.36),
        "dirt_dry": ((110, 88, 60), (142, 114, 80), (170, 140, 100), 0.34),
        "rock_gray": ((82, 87, 94), (103, 109, 116), (125, 131, 138), 0.30),
        "rock_slate": ((74, 81, 90), (94, 102, 112), (115, 123, 133), 0.30),
        "rock_brown": ((114, 92, 74), (140, 114, 92), (165, 137, 112), 0.30),
        "rock_sandstone": ((128, 98, 72), (158, 123, 91), (185, 149, 113), 0.30),
        "rock_mountain": ((88, 94, 102), (110, 116, 124), (132, 138, 146), 0.30),
        "rock_snow": ((198, 218, 238), (228, 238, 247), (246, 250, 253), 0.14),
        "snow": ((202, 222, 240), (232, 241, 248), (247, 250, 253), 0.12),
        "ice": ((124, 158, 182), (164, 194, 214), (206, 228, 240), 0.20),
        "sand_beach": ((190, 165, 122), (214, 190, 146), (232, 211, 170), 0.18),
        "beach_wet": ((134, 114, 84), (156, 134, 100), (176, 154, 119), 0.18),
        "sand_desert": ((185, 139, 82), (216, 178, 120), (234, 208, 162), 0.16),
        "sand_dunes": ((182, 136, 79), (214, 176, 118), (236, 210, 164), 0.15),
        "water_ocean": ((18, 48, 84), (32, 76, 118), (58, 110, 152), 0.28),
        "water_shallow": ((26, 82, 94), (46, 114, 120), (76, 146, 146), 0.20),
    }
    c0, c1, c2, gain = presets[kind]
    p0 = np.array(c0, dtype=np.float32)
    p1 = np.array(c1, dtype=np.float32)
    p2 = np.array(c2, dtype=np.float32)
    ramp_vec = p2 - p0
    ramp_dir = ramp_vec / max(float(np.linalg.norm(ramp_vec)), 1.0)

    is_warm_grass = "grass" in kind and kind != "grass_cold"
    is_sedge_earth = (
        kind in ("tundra", "tundra_lichen", "grass_cold", "mud")
        or "dirt" in kind
        or "forest_floor" in kind
    )
    is_bare_rock = "rock" in kind and kind != "rock_snow"

    # Extract scalar luminance brushwork from warehouse sources (preserving silky sigma=3.4 on sand/snow/swamp)
    if is_warm_grass or is_sedge_earth or is_bare_rock:
        band_lo_sigma = 1.35
    else:
        band_lo_sigma = 3.4

    detail_luma = np.zeros((n, n), dtype=np.float32)
    if base_tex_a is not None:
        sa = make_toroidal_seamless(base_tex_a, flatten_sigma=28.0)
        la = 0.299 * sa[..., 0] + 0.587 * sa[..., 1] + 0.114 * sa[..., 2]
        la_band = ndimage.gaussian_filter(la, sigma=band_lo_sigma, mode="wrap") - ndimage.gaussian_filter(
            la, sigma=26.0, mode="wrap"
        )
        if base_tex_b is not None:
            sb = make_toroidal_seamless(base_tex_b, flatten_sigma=28.0)
            lb = 0.299 * sb[..., 0] + 0.587 * sb[..., 1] + 0.114 * sb[..., 2]
            lb_band = ndimage.gaussian_filter(lb, sigma=band_lo_sigma, mode="wrap") - ndimage.gaussian_filter(
                lb, sigma=26.0, mode="wrap"
            )
            raw_band = la_band * f_macro + lb_band * (1.0 - f_macro)
        else:
            raw_band = la_band
        std_b = float(raw_band.std())
        if std_b > 1e-4:
            detail_luma = np.clip((raw_band / std_b) * 8.5, -20.0, 20.0)

    wx_broad = (periodic_fbm(n, min_freq=2, max_freq=5, beta=1.95, seed=seed + 41) - 0.5) * 64.0
    wy_broad = (periodic_fbm(n, min_freq=2, max_freq=5, beta=1.95, seed=seed + 43) - 0.5) * 64.0

    rock_fissure = None
    rock_lip = None
    tactile_fiber = None

    if kind in ("sand_desert", "sand_dunes", "sand_beach", "beach_wet"):
        raw_swell = periodic_fbm(
            n, min_freq=2, max_freq=6, beta=1.95, anisotropy=(2.6, 0.90), angle_rad=0.46, seed=seed + 19
        )
        dune_swell = periodic_warp_sample(raw_swell, wy_broad, wx_broad)
        dune_swell = (dune_swell - float(dune_swell.min())) / max(float(dune_swell.max() - dune_swell.min()), 1e-6)
        t_val = 0.50 * f_macro + 0.36 * dune_swell + 0.14 * f_med
    elif kind in ("snow", "rock_snow"):
        raw_drift = periodic_fbm(
            n, min_freq=2, max_freq=6, beta=1.95, anisotropy=(2.3, 0.92), angle_rad=0.58, seed=seed + 21
        )
        drift = periodic_warp_sample(raw_drift, wy_broad, wx_broad)
        drift = (drift - float(drift.min())) / max(float(drift.max() - drift.min()), 1e-6)
        t_val = 0.52 * f_macro + 0.34 * drift + 0.14 * f_med
    elif kind in ("tundra", "tundra_lichen", "grass_cold"):
        # Subtle 5..14 px (`k = 36..92`) cross-brushed short sedge & subpolar earth fibers (`59849c6f.jpg`)
        f_velvet = periodic_fbm(n, min_freq=4, max_freq=14, beta=1.75, seed=seed + 27)
        sedge_a = periodic_fbm(n, min_freq=26, max_freq=86, beta=1.55, anisotropy=(2.3, 0.86), angle_rad=0.44, seed=seed + 51)
        sedge_b = periodic_fbm(n, min_freq=22, max_freq=78, beta=1.55, anisotropy=(1.9, 0.90), angle_rad=-0.34, seed=seed + 53)
        loam_dab = periodic_fbm(n, min_freq=14, max_freq=54, beta=1.60, seed=seed + 55)
        tactile_fiber = (0.44 * sedge_a + 0.36 * sedge_b + 0.20 * loam_dab - 0.5) * (0.65 + 0.55 * f_med)
        t_val = 0.38 * f_macro + 0.30 * f_med + 0.20 * f_velvet + 0.12 * loam_dab + 0.18 * tactile_fiber
    elif is_bare_rock:
        # Crisp chiseled `8..28 px` stone facets + angular fracture-fissure brushwork (`59849c6f.jpg`, `7b86cebe.jpg`)
        wx_r = (periodic_fbm(n, min_freq=3, max_freq=12, beta=1.70, seed=seed + 61) - 0.5) * 16.0
        wy_r = (periodic_fbm(n, min_freq=3, max_freq=12, beta=1.70, seed=seed + 63) - 0.5) * 16.0
        macro_lit, macro_gap = toroidal_voronoi_rock_facets(
            n, n_cells=58, seed=seed + 71, warp_x=wx_r * 1.3, warp_y=wy_r * 1.3, angle_rad=-0.44, stretch=1.65
        )
        med_lit, med_gap = toroidal_voronoi_rock_facets(
            n, n_cells=290, seed=seed + 77, warp_x=wx_r * 0.75, warp_y=wy_r * 0.75, angle_rad=-0.44, stretch=1.40
        )
        strata_raw = periodic_fbm(
            n, min_freq=5, max_freq=28, beta=1.55, anisotropy=(2.8, 0.80), angle_rad=-0.44, seed=seed + 23
        )
        strata = periodic_warp_sample(strata_raw, wy_r * 0.8, wx_r * 0.8)
        stone_grain = periodic_fbm(n, min_freq=16, max_freq=68, beta=1.55, seed=seed + 83)

        facet_tone = ndimage.gaussian_filter(0.54 * (macro_lit * 0.5 + 0.5) + 0.46 * (med_lit * 0.5 + 0.5), sigma=0.75, mode="wrap")
        t_val = 0.32 * f_macro + 0.34 * facet_tone + 0.22 * strata + 0.12 * stone_grain

        # Crisp fine dark angular fracture fissures + subtle sunlit NW chisel lip along slab joints
        fiss_macro = np.exp(-0.5 * (macro_gap / 1.55) ** 2)
        fiss_med = np.exp(-0.5 * (med_gap / 1.25) ** 2) * (0.45 + 0.55 * f_med)
        rock_fissure = np.clip(0.85 * fiss_macro + 0.62 * fiss_med, 0.0, 1.0)
        lip_macro = np.exp(-0.5 * ((macro_gap - 2.4) / 1.35) ** 2) * np.clip(macro_lit + 0.3, 0.0, 1.0)
        lip_med = np.exp(-0.5 * ((med_gap - 2.0) / 1.15) ** 2) * np.clip(med_lit + 0.3, 0.0, 1.0) * 0.65
        rock_lip = np.clip(lip_macro + lip_med, 0.0, 1.0)
        tactile_fiber = stone_grain - 0.5
    elif is_warm_grass:
        # Directional `4..12 px` (`k = 40..104`) grass-blade & moss watercolor paper texture (`342360ca.jpg`)
        f_tuft = periodic_fbm(n, min_freq=6, max_freq=22, beta=1.65, seed=seed + 31)
        wisp_a = periodic_fbm(n, min_freq=34, max_freq=98, beta=1.50, anisotropy=(2.4, 0.84), angle_rad=0.54, seed=seed + 89)
        wisp_b = periodic_fbm(n, min_freq=28, max_freq=88, beta=1.52, anisotropy=(2.1, 0.88), angle_rad=-0.36, seed=seed + 91)
        moss_paper = periodic_fbm(n, min_freq=16, max_freq=64, beta=1.58, seed=seed + 93)
        tactile_fiber = (0.42 * wisp_a + 0.34 * wisp_b + 0.24 * moss_paper - 0.5) * (0.62 + 0.58 * f_tuft)
        t_val = 0.28 * f_macro + 0.26 * f_med + 0.20 * f_blade + 0.14 * f_tuft + 0.12 * moss_paper + 0.20 * tactile_fiber
    elif kind == "water_ocean":
        wave_iso = periodic_fbm(n, min_freq=5, max_freq=28, beta=1.25, seed=seed + 37)
        t_val = 0.30 * f_macro + 0.44 * wave_iso + 0.26 * f_brush
    elif kind in ("swamp", "water_shallow"):
        calm_swell = warped_fbm(n, seed=seed + 37, min_freq=2, max_freq=8, warp_px=22.0)
        t_val = 0.48 * f_macro + 0.36 * calm_swell + 0.16 * f_med
    elif "forest_floor" in kind or kind == "mud":
        # Tactile `6..20 px` (`k = 24..76`) woodland humus, fallen leaf-duff & damp loam brushstrokes!
        f_dab = warped_fbm(n, seed=seed + 33, min_freq=4, max_freq=14, warp_px=16.0)
        humus_a = periodic_fbm(n, min_freq=24, max_freq=76, beta=1.50, anisotropy=(2.1, 0.86), angle_rad=0.42, seed=seed + 97)
        humus_b = periodic_fbm(n, min_freq=18, max_freq=68, beta=1.52, anisotropy=(1.8, 0.90), angle_rad=-0.38, seed=seed + 99)
        duff_clump = periodic_fbm(n, min_freq=10, max_freq=38, beta=1.60, seed=seed + 101)
        tactile_fiber = (0.42 * humus_a + 0.36 * humus_b + 0.22 * duff_clump - 0.5) * (0.68 + 0.56 * f_dab)
        t_val = 0.28 * f_macro + 0.26 * f_med + 0.24 * f_dab + 0.22 * duff_clump + 0.22 * tactile_fiber
    else:
        # `dirt`, `dirt_dry`, `ice`: tactile `5..14 px` earthy bristle & loam brush strokes
        f_dab = periodic_fbm(n, min_freq=5, max_freq=18, beta=1.70, seed=seed + 33)
        if is_sedge_earth:
            earth_a = periodic_fbm(n, min_freq=24, max_freq=84, beta=1.55, anisotropy=(2.0, 0.88), angle_rad=0.38, seed=seed + 97)
            earth_b = periodic_fbm(n, min_freq=16, max_freq=62, beta=1.58, seed=seed + 99)
            tactile_fiber = (0.55 * earth_a + 0.45 * earth_b - 0.5) * (0.65 + 0.55 * f_dab)
            t_val = 0.34 * f_macro + 0.30 * f_med + 0.24 * f_dab + 0.12 * earth_b + 0.18 * tactile_fiber
        else:
            t_val = 0.36 * f_macro + 0.34 * f_med + 0.30 * f_dab

    t = np.clip(t_val, 0.0, 1.0)[..., None]
    rgb = np.where(t < 0.5, p0 + (p1 - p0) * (t * 2.0), p1 + (p2 - p1) * ((t - 0.5) * 2.0))
    rgb += detail_luma[..., None] * ramp_dir[None, None, :] * (gain * 1.35)

    if rock_fissure is not None and rock_lip is not None:
        # Chiseled dark crevice lines + subtle sunlit chisel lips along angular stone facets
        crev_col = p0 * 0.66
        fiss_w = (rock_fissure * 0.44)[..., None]
        rgb = rgb * (1.0 - fiss_w) + crev_col[None, None, :] * fiss_w
        rgb += rock_lip[..., None] * (p2 - p1)[None, None, :] * 0.38

    # Surface-specific soft hand-painted washes (strictly periodic, zero 2-px static or contour loops)
    if "forest_floor" in kind:
        # Dappled woodland moss cushions + fallen warm-ochre/russet leaf litter + damp humus hollows
        moss_f = warped_fbm(n, seed=seed + 131, min_freq=2, max_freq=6, warp_px=26.0)
        leaf_f = warped_fbm(n, seed=seed + 137, min_freq=3, max_freq=9, warp_px=20.0)
        hollow_f = warped_fbm(n, seed=seed + 141, min_freq=2, max_freq=6, warp_px=24.0)
        moss_w = ndimage.gaussian_filter(np.clip((moss_f - 0.46) * 2.2, 0.0, 1.0), sigma=2.2, mode="wrap")[..., None]
        leaf_w = ndimage.gaussian_filter(np.clip((leaf_f - 0.52) * 2.4, 0.0, 1.0), sigma=1.8, mode="wrap")[..., None]
        hollow_w = ndimage.gaussian_filter(np.clip((0.48 - hollow_f) * 2.1, 0.0, 1.0), sigma=2.4, mode="wrap")[..., None]
        moss_col = np.array([52.0, 82.0, 31.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 16.0
        leaf_col = np.array([120.0, 82.0, 38.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 18.0
        hollow_col = np.array([34.0, 36.0, 22.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 10.0
        m_gain = 0.54 if kind == "forest_floor_moss" else (0.30 if kind == "forest_floor_pine" else 0.40)
        l_gain = 0.42 if kind in ("forest_floor", "forest_floor_pine") else 0.28
        rgb = rgb * (1.0 - m_gain * moss_w) + moss_col * (m_gain * moss_w)
        rgb = rgb * (1.0 - l_gain * leaf_w) + leaf_col * (l_gain * leaf_w)
        rgb = rgb * (1.0 - 0.32 * hollow_w) + hollow_col * (0.32 * hollow_w)
    elif kind == "swamp":
        pool = ndimage.gaussian_filter(np.clip((0.48 - f_macro) * 2.0, 0.0, 0.52), sigma=3.0, mode="wrap")[..., None]
        rgb = rgb * (1.0 - pool) + np.array([28.0, 46, 38.0], dtype=np.float32) * pool
        moss_sheen = ndimage.gaussian_filter(np.clip((f_med - 0.62) * 2.2, 0.0, 0.42), sigma=3.2, mode="wrap")[..., None]
        rgb = rgb * (1.0 - moss_sheen) + np.array([54.0, 79.0, 60.0], dtype=np.float32) * moss_sheen
    elif kind == "mud":
        # Tactile damp bog-earth with dark peat hollows, damp olive-moss patches & warm loam streaks
        puddle = ndimage.gaussian_filter(np.clip((0.46 - f_macro) * 2.1, 0.0, 0.48), sigma=2.2, mode="wrap")[..., None]
        rgb = rgb * (1.0 - puddle) + np.array([34.0, 30.0, 22.0], dtype=np.float32) * puddle
        moss_m = ndimage.gaussian_filter(np.clip((warped_fbm(n, seed=seed + 149, min_freq=3, max_freq=7, warp_px=22.0) - 0.52) * 2.2, 0.0, 0.40), sigma=2.0, mode="wrap")[..., None]
        rgb = rgb * (1.0 - moss_m) + np.array([54.0, 72.0, 34.0], dtype=np.float32) * moss_m
        sheen = ndimage.gaussian_filter(np.clip((f_med - 0.60) * 2.2, 0.0, 0.36), sigma=2.0, mode="wrap")[..., None]
        rgb = rgb * (1.0 - sheen) + np.array([86.0, 74.0, 54.0], dtype=np.float32) * sheen
    elif kind in ("grass_lush", "grass_meadow", "grass_clover", "grass_forest"):
        # Multi-hue olive-gold to deep-moss mottled watercolor washes (`342360ca.jpg`, `b7a8aa50.jpg`)
        gold_field = warped_fbm(n, seed=seed + 105, min_freq=2, max_freq=5, warp_px=30.0)
        moss_field = warped_fbm(n, seed=seed + 109, min_freq=2, max_freq=5, warp_px=28.0)
        gold_w = ndimage.gaussian_filter(np.clip((gold_field - 0.44) * 2.1, 0.0, 1.0), sigma=2.8, mode="wrap")[..., None]
        moss_w = ndimage.gaussian_filter(np.clip((0.54 - moss_field) * 2.1, 0.0, 1.0), sigma=2.8, mode="wrap")[..., None]
        gold_col = np.array([134.0, 136.0, 48.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 18.0
        moss_col = np.array([42.0, 72.0, 29.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 14.0
        gold_gain = 0.28 if kind == "grass_forest" else 0.40
        moss_gain = 0.42 if kind in ("grass_forest", "grass_clover") else 0.34
        rgb = rgb * (1.0 - gold_gain * gold_w) + gold_col * (gold_gain * gold_w)
        rgb = rgb * (1.0 - moss_gain * moss_w) + moss_col * (moss_gain * moss_w)
    elif kind in ("tundra", "tundra_lichen", "grass_cold"):
        # Patchy tawny-sedge + muted subpolar olive-moss + pale dusty lichen variation (`59849c6f.jpg`)
        sedge_f = warped_fbm(n, seed=seed + 113, min_freq=2, max_freq=6, warp_px=26.0)
        moss_f = warped_fbm(n, seed=seed + 117, min_freq=2, max_freq=6, warp_px=26.0)
        lich_f = warped_fbm(n, seed=seed + 121, min_freq=3, max_freq=7, warp_px=22.0)
        sedge_w = ndimage.gaussian_filter(np.clip((sedge_f - 0.46) * 2.1, 0.0, 1.0), sigma=2.6, mode="wrap")[..., None]
        moss_w = ndimage.gaussian_filter(np.clip((0.52 - moss_f) * 2.1, 0.0, 1.0), sigma=2.6, mode="wrap")[..., None]
        lich_w = ndimage.gaussian_filter(np.clip((lich_f - 0.54) * 2.2, 0.0, 1.0), sigma=2.4, mode="wrap")[..., None]
        sedge_col = np.array([140.0, 108.0, 65.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 16.0
        moss_col = np.array([76.0, 91.0, 52.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 14.0
        lich_col = np.array([154.0, 149.0, 122.0], dtype=np.float32) + (f_med[..., None] - 0.5) * 12.0
        s_gain = 0.30 if kind == "grass_cold" else 0.42
        m_gain = 0.40 if kind == "grass_cold" else 0.34
        l_gain = 0.44 if kind == "tundra_lichen" else 0.24
        rgb = rgb * (1.0 - s_gain * sedge_w) + sedge_col * (s_gain * sedge_w)
        rgb = rgb * (1.0 - m_gain * moss_w) + moss_col * (m_gain * moss_w)
        rgb = rgb * (1.0 - l_gain * lich_w) + lich_col * (l_gain * lich_w)

    # Broad painterly NW brushstroke bevel + fine tactile bristle bevel on turf/earth/rock
    bump_sigma = 0.95 if (is_warm_grass or is_sedge_earth or is_bare_rock) else 1.8
    bump = ndimage.gaussian_filter(0.62 * t_val + 0.38 * f_brush, sigma=bump_sigma, mode="wrap")
    gx1 = np.roll(bump, -4, axis=1) - np.roll(bump, 4, axis=1)
    gy1 = np.roll(bump, -4, axis=0) - np.roll(bump, 4, axis=0)
    gx2 = np.roll(bump, -9, axis=1) - np.roll(bump, 9, axis=1)
    gy2 = np.roll(bump, -9, axis=0) - np.roll(bump, 9, axis=0)
    if kind in ("snow", "rock_snow", "swamp"):
        relief_scale = 4.2
    elif "sand" in kind or "beach" in kind:
        relief_scale = 5.2
    elif kind in ("tundra", "tundra_lichen", "grass_cold"):
        relief_scale = 8.5
    elif "forest_floor" in kind or kind == "mud":
        relief_scale = 13.0
    elif is_bare_rock:
        relief_scale = 14.5
    else:
        relief_scale = 11.2
    rgb += (-0.52 * (gx1 + gy1) - 0.48 * (gx2 + gy2))[..., None] * relief_scale

    if tactile_fiber is not None:
        fgx = np.roll(tactile_fiber, -2, axis=1) - np.roll(tactile_fiber, 2, axis=1)
        fgy = np.roll(tactile_fiber, -2, axis=0) - np.roll(tactile_fiber, 2, axis=0)
        fine_relief = 10.5 if is_bare_rock else (8.5 if is_warm_grass else 7.5)
        rgb += (-(fgx + fgy))[..., None] * ramp_dir[None, None, :] * fine_relief

    rgba = np.zeros((n, n, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return Image.fromarray(rgba, mode="RGBA")


# ---------------------------------------------------------------------------
# Curated Asset Roster & Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpriteSpec:
    filename: str
    tier: str  # decal | understory | prop | canopy
    min_size_tiles: float
    max_size_tiles: float
    rotatable: bool
    casts_shadow: bool
    biomes: list[str]
    source_kind: str  # existing | warehouse | synthesized
    warehouse_rel: str  # relative to warehouse root if warehouse/existing
    attribution: str
    # Processing options for warehouse sprites or generator callback for synthesized sprites
    max_dim: int = 384
    sat_scale: float = 0.96
    val_scale: float = 0.96
    gamma: float = 1.03
    warm_shift: tuple[float, float, float] = (1.0, 1.0, 0.97)
    ink_strength: float = 0.40
    recolor_deadwood: bool = False
    generator: Callable[[], np.ndarray] | None = None


def build_sprite_specs(rock_grain: np.ndarray | None) -> list[SpriteSpec]:
    return [
        # --- 14 Existing Sprites (preserved at exact filenames) ---
        SpriteSpec("grassclump_a.png", "decal", 0.40, 0.75, False, False, ["lush_meadow", "temperate_forest", "savanna", "tundra"], "existing", "nature/plants/temperate/brush/grassclump_a.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush"),
        SpriteSpec("grassclump_c.png", "decal", 0.40, 0.75, False, False, ["lush_meadow", "temperate_forest", "savanna", "tundra"], "existing", "nature/plants/temperate/brush/grassclump_c.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush"),
        SpriteSpec("grassclump_g.png", "decal", 0.40, 0.75, False, False, ["lush_meadow", "temperate_forest", "savanna", "tundra"], "existing", "nature/plants/temperate/brush/grassclump_g.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush"),
        SpriteSpec("grass_patch5_blu.png", "decal", 0.45, 0.85, True, False, ["lush_meadow", "temperate_forest", "swamp"], "existing", "nature/plants/temperate/brush/grass_patch5_blu.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush"),
        SpriteSpec("dense_clover_patch_plant.png", "decal", 0.40, 0.75, True, False, ["lush_meadow", "temperate_forest", "swamp"], "existing", "nature/plants/dense_clover_patch_plant.png", "Maptool Objects, N Bushes plants stuff/Clovers 01"),
        SpriteSpec("white_aa_a.png", "decal", 0.35, 0.55, False, False, ["lush_meadow", "alpine"], "existing", "nature/plants/flowers/white_aa_a.png", "Maptool Backgrounds, Enviroment/Plants/Flowers"),
        SpriteSpec("wasurenagusa_blu.png", "decal", 0.35, 0.55, True, False, ["lush_meadow", "temperate_forest"], "existing", "nature/plants/flowers/wasurenagusa_blu.png", "Maptool Backgrounds, Enviroment/Plants/Flowers"),
        SpriteSpec("red_flower_jhd_c.png", "decal", 0.30, 0.45, True, False, ["lush_meadow", "jungle"], "existing", "nature/plants/flowers/red_flower_jhd_c.png", "Maptool Backgrounds, Enviroment/Plants/Flowers"),
        SpriteSpec("zinnia_gold_small_b.png", "decal", 0.35, 0.50, True, False, ["lush_meadow", "savanna"], "existing", "nature/plants/flowers/zinnia_gold_small_b.png", "Maptool Backgrounds, Enviroment/Plants/Flowers"),
        SpriteSpec("zinnia_purple_small_b.png", "decal", 0.35, 0.50, True, False, ["lush_meadow", "tundra"], "existing", "nature/plants/flowers/zinnia_purple_small_b.png", "Maptool Backgrounds, Enviroment/Plants/Flowers"),
        SpriteSpec("rock1sm.png", "decal", 0.30, 0.55, True, False, ["alpine", "tundra", "temperate_forest", "coast"], "existing", "nature/rocks/generic/rock1sm.png", "Maptool Backgrounds, Enviroment/Rocky/Generic"),
        SpriteSpec("rock3s.png", "decal", 0.30, 0.55, True, False, ["alpine", "tundra", "temperate_forest", "coast"], "existing", "nature/rocks/generic/rock3s.png", "Maptool Backgrounds, Enviroment/Rocky/Generic"),
        SpriteSpec("stones_dotw_tan_gt_lrk.png", "decal", 0.45, 0.85, True, False, ["desert", "savanna", "coast", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1141, kind="cobbles_tan", size=256)),
        SpriteSpec("random_stones03.png", "decal", 0.45, 0.85, True, False, ["alpine", "tundra", "coast", "desert"], "existing", "nature/rocks/cluster/random_stones03.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster"),

        # --- Tier 4: Canopies & Spreading Root Trunks (`canopy`, 2.5 - 5.5 tiles) ---
        SpriteSpec("canopy_gnarled_roots_a.png", "canopy", 3.2, 5.2, True, True, ["temperate_forest", "jungle", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_gnarled_root_trunk(seed=101, n_roots=10, size=512)),
        SpriteSpec("canopy_gnarled_roots_b.png", "canopy", 3.0, 4.8, True, True, ["temperate_forest", "jungle", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_gnarled_root_trunk(seed=205, n_roots=8, size=512)),
        SpriteSpec("canopy_temperate_billow_a.png", "canopy", 3.2, 5.4, True, True, ["temperate_forest", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=301, style="temperate_olive", size=512)),
        SpriteSpec("canopy_temperate_billow_b.png", "canopy", 3.0, 5.0, True, True, ["temperate_forest", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=309, style="temperate_emerald", size=512)),
        SpriteSpec("canopy_oak_crown_a.png", "canopy", 3.0, 5.2, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/temperate/trees/oak/oak_aa3.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Oak", max_dim=512, sat_scale=0.92, val_scale=0.95, gamma=1.06, warm_shift=(1.02, 1.0, 0.92), ink_strength=0.46),
        SpriteSpec("canopy_oak_crown_b.png", "canopy", 3.0, 5.0, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/temperate/trees/cluster/trees03.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Cluster", max_dim=512, sat_scale=1.08, val_scale=0.94, gamma=1.08, warm_shift=(0.98, 1.03, 0.90), ink_strength=0.48),
        SpriteSpec("canopy_broadleaf_crown_a.png", "canopy", 3.2, 5.4, True, True, ["temperate_forest", "jungle", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=419, style="broadleaf_warm", size=512)),
        SpriteSpec("canopy_jungle_emergent.png", "canopy", 3.4, 5.5, True, True, ["jungle"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=407, style="jungle_emergent", size=512)),
        SpriteSpec("canopy_palm_fan_a.png", "canopy", 2.6, 4.4, True, True, ["jungle", "coast"], "warehouse", "nature/plants/warm/trees/palm/evermotion_plants001.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees/Palm", max_dim=448, sat_scale=0.90, val_scale=0.88, gamma=1.08, warm_shift=(1.08, 1.00, 0.78), ink_strength=0.46),
        SpriteSpec("canopy_palm_cluster_b.png", "canopy", 2.8, 4.8, True, True, ["jungle", "coast"], "warehouse", "nature/plants/warm/trees/palm/cocopalm_aa5.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees/Palm", max_dim=512, sat_scale=1.02, val_scale=0.95, gamma=1.04, warm_shift=(1.06, 1.02, 0.82), ink_strength=0.44),
        SpriteSpec("canopy_pine_boreal_a.png", "canopy", 2.6, 4.4, True, True, ["taiga", "alpine", "temperate_forest"], "warehouse", "nature/plants/temperate/trees/fir/fir_aa5.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Fir", max_dim=448, sat_scale=0.98, val_scale=0.98, gamma=1.02, warm_shift=(1.0, 1.02, 0.95), ink_strength=0.42),
        SpriteSpec("canopy_pine_boreal_b.png", "canopy", 2.6, 4.4, True, True, ["taiga", "alpine"], "warehouse", "nature/plants/temperate/trees/pine/evermotion_plants022.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Pine", max_dim=448, sat_scale=1.04, val_scale=0.90, gamma=1.08, warm_shift=(0.96, 1.02, 0.92), ink_strength=0.46),
        SpriteSpec("canopy_spruce_boreal_c.png", "canopy", 2.5, 4.2, True, True, ["taiga", "alpine", "tundra"], "warehouse", "nature/plants/temperate/trees/spruce/evermotion_plants057.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Spruce", max_dim=448, sat_scale=1.08, val_scale=0.86, gamma=1.12, warm_shift=(0.90, 1.02, 0.94), ink_strength=0.48),
        SpriteSpec("canopy_pine_snow_a.png", "canopy", 2.6, 4.4, True, True, ["taiga", "alpine", "snowfield", "tundra"], "warehouse", "nature/plants/cold/trees/snowy_pine_c.png", "Maptool Backgrounds, Enviroment/Plants/Cold/Trees", max_dim=448, sat_scale=0.96, val_scale=0.96, gamma=1.02, warm_shift=(0.98, 1.0, 1.02), ink_strength=0.42),
        SpriteSpec("canopy_pine_snow_b.png", "canopy", 2.5, 4.0, True, True, ["taiga", "alpine", "snowfield", "tundra"], "warehouse", "nature/plants/cold/trees/snowy_pine_b.png", "Maptool Backgrounds, Enviroment/Plants/Cold/Trees", max_dim=416, sat_scale=0.96, val_scale=0.96, gamma=1.02, warm_shift=(0.98, 1.0, 1.02), ink_strength=0.42),
        SpriteSpec("canopy_swamp_willow.png", "canopy", 2.8, 4.8, True, True, ["swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=511, style="swamp_willow", size=512)),
        SpriteSpec("canopy_deadwood_snag_a.png", "canopy", 2.5, 4.2, True, True, ["swamp", "savanna", "tundra", "desert"], "warehouse", "nature/plants/cold/trees/treewhite.png", "Maptool Backgrounds, Enviroment/Plants/Cold/Trees", max_dim=448, recolor_deadwood=True, ink_strength=0.52),
        SpriteSpec("canopy_deadwood_snag_b.png", "canopy", 2.6, 4.4, True, True, ["swamp", "savanna", "taiga"], "warehouse", "nature/plants/dead/trees/tree4_700_pix.png", "Maptool Backgrounds, Enviroment/Plants/Dead/Trees", max_dim=448, sat_scale=0.92, val_scale=0.92, gamma=1.06, warm_shift=(1.04, 0.98, 0.90), ink_strength=0.44),
        SpriteSpec("canopy_savanna_acacia.png", "canopy", 3.0, 5.0, True, True, ["savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=613, style="savanna_acacia", size=512)),
        SpriteSpec("canopy_savanna_scrub_a.png", "canopy", 2.5, 4.0, True, True, ["savanna", "lush_meadow"], "warehouse", "nature/plants/warm/trees/tree109.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees", max_dim=448, sat_scale=0.92, val_scale=0.92, gamma=1.06, warm_shift=(1.06, 1.0, 0.86), ink_strength=0.44),

        # --- Tier 3: Mid-Scale Props (`prop`, 1.2 - 3.8 tiles) ---
        SpriteSpec("prop_log_mossy_fallen_a.png", "prop", 2.2, 3.8, True, True, ["temperate_forest", "jungle", "taiga", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=480, generator=lambda: synth_mossy_fallen_log(seed=701, hollow=False)),
        SpriteSpec("prop_log_hollow_mossy_b.png", "prop", 2.0, 3.5, True, True, ["temperate_forest", "swamp", "jungle"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=480, generator=lambda: synth_mossy_fallen_log(seed=719, hollow=True)),
        SpriteSpec("prop_log_mossy_forked.png", "prop", 1.8, 3.2, True, True, ["temperate_forest", "swamp", "jungle"], "warehouse", "nature/plants/dead/fallen/decaying_log2.png", "Maptool Backgrounds, Enviroment/Plants/Dead/Fallen", max_dim=448, sat_scale=0.95, val_scale=0.94, gamma=1.06, ink_strength=0.46),
        SpriteSpec("prop_log_mossy_bark.png", "prop", 1.8, 3.2, True, True, ["temperate_forest", "taiga", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=480, generator=lambda: synth_mossy_fallen_log(seed=733, hollow=False, style="bark_mossy")),
        SpriteSpec("prop_log_deadwood.png", "prop", 1.6, 2.8, True, True, ["taiga", "savanna", "tundra", "coast"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=448, generator=lambda: synth_mossy_fallen_log(seed=751, hollow=False, style="deadwood")),
        SpriteSpec("prop_stump_cut_wood.png", "prop", 1.2, 1.8, True, True, ["temperate_forest", "taiga", "lush_meadow"], "warehouse", "nature/plants/dead/stumps/stump.png", "Maptool Backgrounds, Enviroment/Plants/Dead/Stumps", max_dim=280, sat_scale=0.95, val_scale=0.94, gamma=1.05, ink_strength=0.44),
        SpriteSpec("prop_stump_mossy_a.png", "prop", 1.3, 2.1, True, True, ["temperate_forest", "jungle", "swamp"], "warehouse", "nature/plants/dead/stumps/smoothcut_surf2.png", "Maptool Backgrounds, Enviroment/Plants/Dead/Stumps", max_dim=320, sat_scale=0.94, val_scale=0.94, gamma=1.06, ink_strength=0.44),
        SpriteSpec("prop_stump_hollow_roots.png", "prop", 1.5, 2.4, True, True, ["temperate_forest", "swamp", "taiga"], "warehouse", "nature/plants/dead/stumps/hollow_surf2.png", "Maptool Backgrounds, Enviroment/Plants/Dead/Stumps", max_dim=352, sat_scale=1.05, val_scale=0.88, gamma=1.08, warm_shift=(1.06, 0.98, 0.88), ink_strength=0.48),
        SpriteSpec("prop_boulder_stepped_slate_a.png", "prop", 2.2, 3.8, True, True, ["temperate_forest", "alpine", "taiga", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=480, generator=lambda: synth_stepped_boulder(seed=801, style="slate_mossy", size=480, n_steps=5, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_stepped_mossy_b.png", "prop", 1.6, 2.8, True, True, ["temperate_forest", "jungle", "swamp", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=416, generator=lambda: synth_stepped_boulder(seed=817, style="forest_mossy", size=416, n_steps=4, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_mossy_oval.png", "prop", 1.4, 2.4, True, True, ["temperate_forest", "lush_meadow", "swamp"], "warehouse", "nature/rocks/rounded_mossy_boulder_rock.png", "Maptool Objects, Caves/Big rocks", max_dim=352, sat_scale=1.05, val_scale=0.96, gamma=1.04, ink_strength=0.46),
        SpriteSpec("prop_boulder_mossy_round.png", "prop", 1.3, 2.2, True, True, ["temperate_forest", "taiga", "tundra"], "warehouse", "nature/rocks/round_mossy_stone_boulder.png", "Maptool Objects, Caves/Big rocks", max_dim=352, sat_scale=1.05, val_scale=0.96, gamma=1.04, ink_strength=0.46),
        SpriteSpec("prop_boulder_granite_grey.png", "prop", 1.6, 3.0, True, True, ["alpine", "tundra", "taiga", "coast"], "warehouse", "nature/rocks/boulders/boulder_big_e.png", "Maptool Backgrounds, Enviroment/Rocky/Boulders", max_dim=384, sat_scale=0.95, val_scale=0.88, gamma=1.10, ink_strength=0.50),
        SpriteSpec("prop_boulder_crag_warm.png", "prop", 1.5, 2.8, True, True, ["savanna", "desert", "alpine"], "warehouse", "nature/rocks/boulders/boulder_big_p.png", "Maptool Backgrounds, Enviroment/Rocky/Boulders", max_dim=384, sat_scale=0.98, val_scale=0.94, gamma=1.05, ink_strength=0.46),
        SpriteSpec("prop_boulder_slate_dark.png", "prop", 1.4, 2.5, True, True, ["alpine", "tundra", "coast"], "warehouse", "nature/rocks/large/rock_large1_lrk_b.png", "Maptool Backgrounds, Enviroment/Rocky/Large", max_dim=352, sat_scale=0.90, val_scale=1.04, gamma=1.0, warm_shift=(1.02, 1.0, 0.94), ink_strength=0.46),
        SpriteSpec("prop_boulder_sandstone_mesa_a.png", "prop", 1.8, 3.4, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=448, generator=lambda: synth_fractured_sandstone_outcrop(seed=833, size=448, variant="mesa", base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_sandstone_crag_b.png", "prop", 1.3, 2.3, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=352, generator=lambda: synth_fractured_sandstone_outcrop(seed=849, size=352, variant="crag", base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_snow_crag_a.png", "prop", 1.8, 3.2, True, True, ["alpine", "snowfield", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=448, generator=lambda: synth_snow_mantled_crag(seed=865, size=448, cluster=False, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_snow_cluster.png", "prop", 1.5, 2.6, True, True, ["alpine", "snowfield", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=416, generator=lambda: synth_snow_mantled_crag(seed=829, size=416, cluster=True, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_coastal_wet_a.png", "prop", 1.5, 2.8, True, True, ["coast"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=416, generator=lambda: synth_stepped_boulder(seed=881, style="coastal_wet", size=416, n_steps=4, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_stones_mossy_cluster.png", "prop", 1.2, 2.0, True, True, ["temperate_forest", "swamp", "lush_meadow", "coast"], "warehouse", "nature/rocks/cluster/random_stones26.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster", max_dim=352, sat_scale=0.98, val_scale=0.94, gamma=1.05, ink_strength=0.44),
        SpriteSpec("prop_stones_crag_cluster.png", "prop", 1.2, 2.0, True, True, ["alpine", "tundra", "taiga"], "warehouse", "nature/rocks/cluster/random_stones02.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster", max_dim=352, sat_scale=0.96, val_scale=0.94, gamma=1.05, ink_strength=0.44),
        SpriteSpec("prop_stones_cairn_pile.png", "prop", 1.2, 1.9, True, True, ["alpine", "tundra", "desert", "savanna"], "warehouse", "nature/rocks/cluster/rocks_dotw_gt.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster", max_dim=320, sat_scale=0.94, val_scale=0.95, gamma=1.04, ink_strength=0.42),

        # --- Tier 2: Understory & Shrubs (`understory`, 0.8 - 2.2 tiles) ---
        SpriteSpec("understory_fern_fronds_a.png", "understory", 1.0, 1.8, True, True, ["temperate_forest", "jungle", "taiga", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=352, generator=lambda: synth_fern_or_bracken(seed=901, multi_cluster=False, size=352)),
        SpriteSpec("understory_bracken_bed_b.png", "understory", 1.3, 2.2, True, True, ["temperate_forest", "jungle", "taiga"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=384, generator=lambda: synth_fern_or_bracken(seed=919, multi_cluster=True, size=384)),
        SpriteSpec("understory_fern_wild_a.png", "understory", 0.9, 1.6, True, True, ["temperate_forest", "taiga", "swamp"], "warehouse", "nature/plants/large_wild_fern.png", "Maptool Objects, N Bushes plants stuff/Fern 02", max_dim=320, sat_scale=1.06, val_scale=0.94, gamma=1.06, warm_shift=(0.98, 1.04, 0.88), ink_strength=0.46),
        SpriteSpec("understory_fern_lush_b.png", "understory", 0.9, 1.6, True, True, ["temperate_forest", "jungle", "swamp"], "warehouse", "nature/plants/lush_forest_fern.png", "Maptool Objects, N Bushes plants stuff/Fern 02", max_dim=320, sat_scale=1.06, val_scale=0.94, gamma=1.06, warm_shift=(0.98, 1.04, 0.88), ink_strength=0.46),
        SpriteSpec("understory_fern_spread_c.png", "understory", 1.0, 1.9, True, True, ["jungle", "temperate_forest"], "warehouse", "nature/plants/fern_big_02.png", "Maptool Objects, N Bushes plants stuff/Fern big 02", max_dim=320, sat_scale=0.96, val_scale=0.94, gamma=1.05, ink_strength=0.44),
        SpriteSpec("understory_jungle_broadleaf_a.png", "understory", 1.0, 1.9, True, True, ["jungle", "swamp"], "warehouse", "nature/plants/large_leafy_jungle_plant.png", "Maptool Objects, N Bushes plants stuff/Elephant ear 01", max_dim=300, sat_scale=1.14, val_scale=0.92, gamma=1.06, warm_shift=(1.02, 1.05, 0.82), ink_strength=0.46),
        SpriteSpec("understory_jungle_broadleaf_b.png", "understory", 1.0, 1.8, True, True, ["jungle"], "warehouse", "nature/plants/broadleaf_forest_plant.png", "Maptool Objects, N Bushes plants stuff/Elephant ear 01", max_dim=300, sat_scale=1.14, val_scale=0.94, gamma=1.05, warm_shift=(1.02, 1.05, 0.82), ink_strength=0.46),
        SpriteSpec("understory_shrub_woodland_a.png", "understory", 1.1, 2.0, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/top_down_dense_bush_cluster.png", "Maptool Objects, N Trees/Baobab 01", max_dim=320, sat_scale=0.94, val_scale=0.94, gamma=1.06, warm_shift=(1.0, 1.0, 0.90), ink_strength=0.46),
        SpriteSpec("understory_shrub_woodland_b.png", "understory", 1.0, 1.9, True, True, ["temperate_forest", "lush_meadow", "taiga"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_woodland_bush(seed=937, style="woodland_olive", size=320)),
        SpriteSpec("understory_shrub_woodland_c.png", "understory", 0.9, 1.7, True, True, ["temperate_forest", "lush_meadow", "jungle"], "warehouse", "nature/plants/bush4.png", "Maptool Objects, N Bushes plants stuff/bush4", max_dim=300, sat_scale=0.84, val_scale=0.88, gamma=1.12, warm_shift=(0.96, 1.0, 0.88), ink_strength=0.48),
        SpriteSpec("understory_shrub_berry_flower.png", "understory", 0.90, 1.65, True, True, ["lush_meadow", "temperate_forest", "taiga"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=300, generator=lambda: synth_woodland_bush(seed=931, style="golden_amber", size=300)),
        SpriteSpec("understory_scrub_dry_a.png", "understory", 0.85, 1.6, True, True, ["savanna", "desert", "tundra"], "warehouse", "nature/plants/warm/brush/dried_grassclump_b.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Brush", max_dim=280, sat_scale=0.92, val_scale=0.92, gamma=1.06, ink_strength=0.40),
        SpriteSpec("understory_tundra_heather.png", "understory", 0.85, 1.6, True, True, ["tundra", "alpine"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=300, generator=lambda: synth_tundra_heather(seed=941, size=300)),
        SpriteSpec("understory_desert_cactus_barrel.png", "understory", 0.85, 1.6, True, True, ["desert"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_desert_cactus_barrel(seed=953, size=320)),
        SpriteSpec("understory_desert_prickly_pear.png", "understory", 0.95, 1.8, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_prickly_pear(seed=967, size=320)),
        SpriteSpec("understory_agave_spiky.png", "understory", 0.85, 1.6, True, True, ["desert", "savanna", "coast"], "warehouse", "nature/plants/plant_14.png", "Maptool Objects, N Bushes plants stuff/Plant 14", max_dim=280, sat_scale=1.08, val_scale=0.88, gamma=1.10, warm_shift=(0.94, 1.04, 0.90), ink_strength=0.46),
        SpriteSpec("understory_cattail_sedge_a.png", "understory", 0.9, 1.7, True, True, ["swamp", "coast"], "warehouse", "nature/plants/water/plants/cattail_b.png", "Maptool Backgrounds, Enviroment/Plants/Water/Plants", max_dim=300, sat_scale=1.0, val_scale=0.98, gamma=1.02, ink_strength=0.38),
        SpriteSpec("understory_swamp_cattails_b.png", "understory", 1.0, 1.8, True, True, ["swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_swamp_cattails(seed=977, size=320)),
        SpriteSpec("understory_dune_grass_a.png", "understory", 0.8, 1.5, True, False, ["coast", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=280, generator=lambda: synth_dune_grass_tuft(seed=983, size=280)),
        SpriteSpec("understory_coastal_driftwood.png", "understory", 1.3, 2.4, True, True, ["coast", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=420, generator=lambda: synth_coastal_driftwood(seed=991)),

        # --- Tier 1: Ground Decals & Micro-Clutter (`decal`, 0.28 - 1.2 tiles) ---
        SpriteSpec("decal_moss_pillow_cluster.png", "decal", 0.55, 1.15, True, False, ["temperate_forest", "jungle", "swamp", "taiga"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_moss_pillow_decal(seed=1009, size=256)),
        SpriteSpec("decal_moss_patch_a.png", "decal", 0.50, 1.05, True, False, ["temperate_forest", "taiga", "swamp", "tundra"], "warehouse", "overlays/ground/mossy/moss_sc1.png", "Maptool Backgrounds, Enviroment/Overlays/Mossy", max_dim=256, sat_scale=0.94, val_scale=0.92, gamma=1.06, ink_strength=0.32),
        SpriteSpec("decal_moss_patch_b.png", "decal", 0.50, 1.05, True, False, ["temperate_forest", "jungle", "swamp"], "warehouse", "overlays/ground/mossy/moss_jungle_grass.png", "Maptool Backgrounds, Enviroment/Overlays/Mossy", max_dim=256, sat_scale=0.98, val_scale=0.94, gamma=1.05, ink_strength=0.32),
        SpriteSpec("decal_clover_lush_a.png", "decal", 0.40, 0.75, True, False, ["lush_meadow", "temperate_forest"], "warehouse", "overlays/ground/clover/clovers_fl_kpl01_c.png", "Maptool Backgrounds, Enviroment/Overlays/Clover", max_dim=180, sat_scale=0.95, val_scale=0.96, gamma=1.02, ink_strength=0.25),
        SpriteSpec("decal_wildflowers_forgetmenot.png", "decal", 0.40, 0.75, True, False, ["temperate_forest", "lush_meadow", "alpine"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=224, generator=lambda: synth_forgetmenot_decal(seed=1021, size=224)),
        SpriteSpec("decal_mushrooms_toadstools.png", "decal", 0.28, 0.42, True, False, ["temperate_forest", "taiga", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=240, generator=lambda: synth_mushroom_cluster(seed=1033, red_caps=True, size=240)),
        SpriteSpec("decal_mushrooms_boletes.png", "decal", 0.30, 0.48, True, False, ["temperate_forest", "taiga", "jungle", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=240, generator=lambda: synth_mushroom_cluster(seed=1049, red_caps=False, size=240)),
        SpriteSpec("decal_leaf_litter_humus.png", "decal", 0.55, 1.10, True, False, ["temperate_forest", "jungle"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1061, kind="leaf_litter", size=256)),
        SpriteSpec("decal_leaves_autumn_a.png", "decal", 0.50, 0.95, True, False, ["temperate_forest"], "warehouse", "overlays/ground/leaves/leaves02_kpl_b.png", "Maptool Backgrounds, Enviroment/Overlays/Leaves", max_dim=256, sat_scale=0.88, val_scale=0.92, gamma=1.06, ink_strength=0.30),
        SpriteSpec("decal_leaves_russet_b.png", "decal", 0.50, 0.95, True, False, ["temperate_forest", "taiga"], "warehouse", "overlays/ground/leaves/leaves03_kpl_b.png", "Maptool Backgrounds, Enviroment/Overlays/Leaves", max_dim=256, sat_scale=0.78, val_scale=0.88, gamma=1.08, warm_shift=(0.96, 1.04, 0.92), ink_strength=0.30),
        SpriteSpec("decal_pine_needles_cones.png", "decal", 0.45, 0.90, True, False, ["taiga", "alpine", "temperate_forest"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1087, kind="pine_cones", size=256)),
        SpriteSpec("decal_pebbles_grey.png", "decal", 0.45, 0.85, True, False, ["alpine", "tundra", "coast", "temperate_forest"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1153, kind="cobbles_slate", size=256)),
        SpriteSpec("decal_coastal_shells.png", "decal", 0.40, 0.75, True, False, ["coast"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1103, kind="coastal_shells", size=256)),
        SpriteSpec("decal_lilypads_blossom.png", "decal", 0.50, 0.95, True, False, ["swamp"], "warehouse", "nature/plants/water/plants/lily_pads_jcd.png", "Maptool Backgrounds, Enviroment/Plants/Water/Plants", max_dim=224, sat_scale=0.96, val_scale=0.96, gamma=1.02, ink_strength=0.30),
        SpriteSpec("decal_lilypads_cluster.png", "decal", 0.45, 0.85, True, False, ["swamp"], "warehouse", "nature/plants/water/plants/lilly_pads2_tpg.png", "Maptool Backgrounds, Enviroment/Plants/Water/Plants", max_dim=200, sat_scale=0.94, val_scale=0.92, gamma=1.06, ink_strength=0.36),
        SpriteSpec("decal_swamp_duckweed.png", "decal", 0.50, 1.00, True, False, ["swamp"], "warehouse", "nature/plants/water/plants/pond_skumb.png", "Maptool Backgrounds, Enviroment/Plants/Water/Plants", max_dim=200, sat_scale=0.94, val_scale=0.92, gamma=1.05, ink_strength=0.25),
        SpriteSpec("decal_snowdrift_wind.png", "decal", 1.80, 3.20, False, False, ["snowfield", "alpine", "tundra", "taiga"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_scatter_decal(seed=1117, kind="snowdrift", size=320)),
        SpriteSpec("decal_ice_fractured.png", "decal", 0.50, 1.05, True, False, ["snowfield", "alpine", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=256, generator=lambda: synth_scatter_decal(seed=1129, kind="ice_fractured", size=256)),
    ]


@dataclass(frozen=True)
class PaletteSpec:
    id: str
    filename: str
    ground_cover: str | None
    recommended_tiles_per_repeat: int
    clutter: bool
    biomes: list[str]
    is_existing: bool
    seed: int
    tex_a_rel: str
    tex_b_rel: str
    attribution: str


PALETTE_SPECS: list[PaletteSpec] = [
    # 22 Existing entries in `assets/terrain/palette.json` (upgraded seamlessly in-place!)
    PaletteSpec("grass_lush", "grass_lush.png", "lush_grass", 4, True, ["lush_meadow", "temperate_forest", "jungle", "coast"], True, 2001, "textures/terrain/grass/dark_green/floor_grass3andsoil.jpg", "textures/terrain/grass/grass_mixed_medium_base_torque3d_mit.png", "Composite from Maptool Textures (Natural/Grass/Dark Green, Torque3D MIT) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_meadow", "grass_meadow.png", "grass", 4, True, ["lush_meadow", "temperate_forest", "coast"], True, 2002, "textures/terrain/grass/grass_mixed_medium_base_torque3d_mit.png", "textures/terrain/grass/dark_green/floor_grass3andsoil.jpg", "Composite from Maptool Textures (Torque3D MIT, Natural/Grass) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_forest", "grass_forest.png", "grass", 4, True, ["temperate_forest", "taiga", "jungle"], True, 2003, "textures/terrain/grass/dark_green/jungle_floor.jpg", "textures/terrain/grass/dark_green/floor_grass3andsoil.jpg", "Composite from Maptool Textures (Natural/Grass/Dark Green) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_dry", "grass_dry.png", "dry_grass", 4, True, ["savanna", "desert"], True, 2004, "textures/terrain/grass/grass_mixed_medium_base_torque3d_mit.png", "textures/terrain/dirt/light/floor_soilandgravel4.jpg", "Composite from Maptool Textures (Torque3D MIT, Natural/Dirt/Light) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_savanna", "grass_savanna.png", "dry_grass", 4, True, ["savanna"], True, 2005, "textures/terrain/grass/grass_mixed_medium_base_torque3d_mit.png", "textures/terrain/dirt/light/floor_soilandgravel5.jpg", "Composite from Maptool Textures (Torque3D MIT, Natural/Dirt/Light) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_cold", "grass_cold.png", "tundra", 6, True, ["tundra", "taiga", "alpine"], True, 2006, "textures/terrain/snow/wintry_tundra.jpg", "textures/terrain/grass/grass_mixed_medium_base_torque3d_mit.png", "Composite from Maptool Textures (Wintry Tundra, Torque3D MIT) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("tundra", "tundra.png", "tundra", 5, True, ["tundra", "alpine"], True, 2007, "textures/terrain/snow/wintry_tundra.jpg", "textures/terrain/rock/gray/vuklek.png", "Composite from Maptool Textures (Wintry Tundra, Natural/Rock/Gray) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("forest_floor", "forest_floor.png", "forest_floor", 4, True, ["temperate_forest", "jungle", "taiga"], True, 2008, "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "textures/terrain/grass/dark_green/jungle_floor.jpg", "Composite from Maptool Textures (Natural/Dirt/Dark, Natural/Grass/Dark Green) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("swamp", "swamp.png", "swamp", 6, True, ["swamp"], True, 2009, "textures/terrain/swamp/swamptilelg_sc_dgw.png", "textures/terrain/swamp/swamptilelgbrown_sc_dgw.png", "Composite from Maptool Textures (Natural/Swamp) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("mud", "mud.png", "swamp", 4, True, ["swamp", "coast"], True, 2010, "textures/terrain/dirt/mud.jpg", "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "Composite from Maptool Textures (mud, Natural/Dirt/Dark) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("dirt", "dirt.png", "dirt", 4, True, ["temperate_forest", "lush_meadow", "savanna"], True, 2011, "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "textures/terrain/dirt/light/floor_soilandgravel3.jpg", "Composite from Maptool Textures (Natural/Dirt) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("dirt_dry", "dirt_dry.png", "dirt", 4, True, ["savanna", "desert"], True, 2012, "textures/terrain/dirt/light/floor_soilandgravel4.jpg", "textures/terrain/dirt/light/floor_soilandgravel5.jpg", "Composite from Maptool Textures (Natural/Dirt/Light) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_gray", "rock_gray.png", "rock", 6, True, ["alpine", "temperate_forest", "tundra", "coast"], True, 2013, "textures/terrain/rock/gray/vuklek.png", "textures/terrain/rock/slate_rough.jpg", "Composite from Maptool Textures (Natural/Rock/Gray, slate rough) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_brown", "rock_brown.png", "rock", 6, True, ["desert", "savanna", "temperate_forest"], True, 2014, "textures/terrain/rock/brown/wet_cavern_floor2_kpl_hrc.png", "textures/terrain/rock/andesite_floor.png", "Composite from Maptool Textures (Natural/Rock/Brown, Andesite Floor) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_mountain", "rock_mountain.png", "rock", 6, True, ["alpine", "tundra", "taiga"], True, 2015, "textures/terrain/rock/slate_rough.jpg", "textures/terrain/rock/gray/vuklek.png", "Composite from Maptool Textures (Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_snow", "rock_snow.png", "snow", 6, True, ["alpine", "snowfield", "tundra"], True, 2016, "textures/terrain/rock/gray/vuklek.png", "textures/terrain/snow/sno_007.jpg", "Composite from Maptool Textures (Natural/Rock/Gray, Natural/Snow) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("snow", "snow.png", "snow", 6, True, ["snowfield", "alpine", "taiga"], True, 2017, "textures/terrain/snow/windshield_7_am.jpg", "textures/terrain/snow/sno_007.jpg", "Composite from Maptool Textures (Natural/Snow) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("ice", "ice.png", None, 5, False, ["snowfield", "alpine", "tundra"], True, 2018, "textures/terrain/snow/windshield_7_am.jpg", "textures/terrain/rock/slate_rough.jpg", "Composite from Maptool Textures (Natural/Snow, Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_beach", "sand_beach.png", "beach", 5, True, ["coast"], True, 2019, "textures/terrain/sand/brown/sands.jpg", "textures/terrain/dirt/light/floor_soilandgravel3.jpg", "Composite from Maptool Textures (Natural/Sand/Brown, Natural/Dirt/Light) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_desert", "sand_desert.png", "desert_sand", 6, True, ["desert"], True, 2020, "textures/terrain/sand/brown/sands.jpg", "textures/terrain/sand/brown/sahara.jpg", "Composite from Maptool Textures (Natural/Sand/Brown) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("water_ocean", "water_ocean.png", "deep_water", 8, False, ["coast"], True, 2021, "textures/terrain/water/ocean/choppy_sea_blue_kpl_hrc.png", "textures/terrain/water/ocean/water1alg_dgw.png", "Composite from Maptool Textures (Natural/Water/Ocean) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("water_shallow", "water_shallow.png", "shallow_water", 6, False, ["coast", "swamp"], True, 2022, "textures/terrain/water/ocean/choppy_sea_green_kpl_hrc.png", "textures/terrain/water/ocean/choppy_sea_blue_kpl_hrc.png", "Composite from Maptool Textures (Natural/Water/Ocean) + periodic synthesis (`tools/curate_terrain_assets.py`)"),

    # 8 New High-Craft Seamless Biome Variants (keeps total <= MAX_PALETTE_ENTRIES = 32!)
    PaletteSpec("forest_floor_moss", "forest_floor_moss.png", "forest_floor", 5, True, ["temperate_forest", "jungle", "swamp"], False, 2023, "textures/terrain/grass/dark_green/jungle_floor.jpg", "textures/terrain/swamp/swamptilelg_sc_dgw.png", "Composite from Maptool Textures (Natural/Grass/Dark Green, Natural/Swamp) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("forest_floor_pine", "forest_floor_pine.png", "forest_floor", 4, True, ["taiga", "temperate_forest", "alpine"], False, 2024, "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "textures/terrain/dirt/light/floor_soilandgravel5.jpg", "Composite from Maptool Textures (Natural/Dirt) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_clover", "grass_clover.png", "lush_grass", 5, True, ["lush_meadow", "temperate_forest"], False, 2025, "textures/terrain/grass/dark_green/floor_grass3andsoil.jpg", "textures/terrain/grass/dark_green/jungle_floor.jpg", "Composite from Maptool Textures (Natural/Grass/Dark Green) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("tundra_lichen", "tundra_lichen.png", "tundra", 5, True, ["tundra", "alpine"], False, 2026, "textures/terrain/snow/wintry_tundra.jpg", "textures/terrain/rock/slate_rough.jpg", "Composite from Maptool Textures (Wintry Tundra, Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_slate", "rock_slate.png", "rock", 6, True, ["temperate_forest", "alpine", "coast"], False, 2027, "textures/terrain/rock/slate_rough.jpg", "textures/terrain/rock/brown/wet_cavern_floor1_kpl_hrc.png", "Composite from Maptool Textures (Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_sandstone", "rock_sandstone.png", "rock", 6, True, ["desert", "savanna"], False, 2028, "textures/terrain/rock/andesite_floor.png", "textures/terrain/rock/brown/wet_cavern_floor2_kpl_hrc.png", "Composite from Maptool Textures (Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_dunes", "sand_dunes.png", "desert_sand", 7, True, ["desert"], False, 2029, "textures/terrain/sand/brown/sahara.jpg", "textures/terrain/sand/brown/sands.jpg", "Composite from Maptool Textures (Natural/Sand/Brown) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("beach_wet", "beach_wet.png", "beach", 5, True, ["coast"], False, 2030, "textures/terrain/sand/brown/sands.jpg", "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "Composite from Maptool Textures (Natural/Sand/Brown, Natural/Dirt/Dark) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
]


# ---------------------------------------------------------------------------
# Source Resolution, Build Pipeline, Attributions & Visual Catalog Sheet
# ---------------------------------------------------------------------------


class WarehouseResolver:
    """Resolve source images from `--warehouse` or `--stage-dir`."""

    def __init__(self, warehouse_dir: Path | None, stage_dir: Path | None) -> None:
        self.warehouse_dir = warehouse_dir
        self.stage_index: dict[str, Path] = {}
        if stage_dir and stage_dir.exists():
            # Index staged files by stem suffix after code prefix (`T41_oak_aa3.png` -> `oak_aa3`)
            for p in stage_dir.rglob("*"):
                if p.is_file() and "_" in p.name:
                    after = p.name.split("_", 1)[1].lower()
                    self.stage_index[after] = p
                    self.stage_index[Path(after).stem] = p

    def load_rgba(self, warehouse_rel: str) -> np.ndarray:
        if self.warehouse_dir is not None:
            cand = self.warehouse_dir / warehouse_rel
            try:
                if cand.exists():
                    return np.asarray(Image.open(cand).convert("RGBA"), dtype=np.uint8)
            except PermissionError:
                pass
        name_low = Path(warehouse_rel).name.lower()
        stem_low = Path(warehouse_rel).stem.lower()
        for key in (name_low, stem_low):
            if key in self.stage_index:
                return np.asarray(Image.open(self.stage_index[key]).convert("RGBA"), dtype=np.uint8)
        raise FileNotFoundError(f"Could not resolve warehouse asset: {warehouse_rel}")

    def try_load_rgb(self, warehouse_rel: str) -> np.ndarray | None:
        try:
            return self.load_rgba(warehouse_rel)[..., :3]
        except Exception:
            return None


def clean_warehouse_sprite(filename: str, rgba: np.ndarray) -> np.ndarray:
    """Repair specific warehouse sprite halos, water skirts, bleached tints & glowing cut-wood faces."""
    arr = rgba.astype(np.float32).copy()
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0

    if filename == "prop_boulder_snow_cluster.png":
        # Strip the smooth bright-white snow-skirt sticker apron around the 3 textured grey boulders,
        # preserving real stone micro-relief and draping per-boulder NW snow caps!
        gx = ndimage.sobel(luma, axis=1)
        gy = ndimage.sobel(luma, axis=0)
        local_grad = ndimage.gaussian_filter(np.hypot(gx, gy), sigma=2.4)
        rock_core = (alpha > 140.0) & (luma > 0.17) & ((luma < 0.76) | (local_grad > 0.14))
        rock_mask = keep_largest_components(
            ndimage.binary_closing(ndimage.binary_opening(rock_core, iterations=2), iterations=3),
            max_count=4,
            min_area=320,
        )
        edt_in = ndimage.distance_transform_edt(rock_mask).astype(np.float32)
        edt_out = ndimage.distance_transform_edt(~rock_mask).astype(np.float32)
        new_alpha = np.clip(edt_in - edt_out + 0.6, 0.0, 1.0) * 255.0

        # Compute per-boulder local NW-facing slope from each boulder's own distance field!
        edt_smooth = ndimage.gaussian_filter(edt_in, sigma=4.0)
        egy, egx = np.gradient(edt_smooth)
        enorm = np.hypot(egx, egy) + 1e-5
        # Outward normal of boulder is `(-egx, -egy) / enorm`; dot with NW `(-0.707, -0.707)` = `(egx + egy) / enorm * 0.707`
        local_nw = np.clip((egx + egy) / enorm * 0.55 + 0.50, 0.0, 1.0)

        h, w = luma.shape
        sz = max(h, w)
        s_noise = warped_fbm(sz, seed=4201, min_freq=3, max_freq=16, warp_px=11.0)[:h, :w]
        fine_s = periodic_fbm(sz, min_freq=14, max_freq=88, beta=1.35, seed=4219)[:h, :w]
        luma_hi = luma - ndimage.gaussian_filter(luma, sigma=3.2)

        snow_cap = rock_mask & (edt_in > 7.5) & ((0.48 * s_noise + 0.52 * local_nw) > 0.60)
        snow_cap = ndimage.binary_opening(ndimage.binary_closing(snow_cap, iterations=2), iterations=1)
        sedt = ndimage.distance_transform_edt(snow_cap).astype(np.float32)
        s_blend = np.clip(sedt / 3.2, 0.0, 1.0)[..., None]

        # Chiseled dark-SE / lit-NW alpine granite retaining 100% of raw crag relief + crisp snow crystals
        stone_base = (
            np.array([48.0, 55.0, 63.0], dtype=np.float32)
            + local_nw[..., None] * np.array([64.0, 68.0, 70.0])
            + luma_hi[..., None] * 145.0
        )
        rim_t = np.clip((7.0 - edt_in) / 7.0, 0.0, 1.0)[..., None]
        stone_col = stone_base * (1.0 - 0.52 * rim_t) + np.array([36.0, 42.0, 48.0], dtype=np.float32) * (0.52 * rim_t)
        cap_col = (
            np.array([186.0, 206.0, 228.0], dtype=np.float32)
            + local_nw[..., None] * np.array([54.0, 40.0, 22.0])
            + (fine_s[..., None] - 0.5) * 26.0
            + luma_hi[..., None] * 48.0
        )
        # Subtle dark crevice line at snow-cap margin
        cap_edge = np.exp(-0.5 * ((sedt - 1.2) / 1.0) ** 2)[..., None] * snow_cap[..., None]
        rgb = stone_col * (1.0 - s_blend) + cap_col * s_blend
        rgb *= 1.0 - 0.24 * cap_edge
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        arr[..., 3] = new_alpha
        return decontaminate_rgba(arr.astype(np.uint8), alpha_cutoff=10)

    if filename in ("decal_lilypads_blossom.png", "decal_lilypads_cluster.png"):
        # Strip 100% of the baked dark/cyan pond-water oval halo; keep strictly green pads + lotus petals!
        is_pad = (alpha > 80.0) & (rgb[..., 1] > 66.0) & ((rgb[..., 1] - rgb[..., 0]) > 13.0) & ((rgb[..., 1] - rgb[..., 2]) > 14.0)
        keep = is_pad.copy()
        if filename == "decal_lilypads_blossom.png":
            petal_core = (alpha > 120.0) & (luma > 0.72)
            if petal_core.sum() > 8:
                pys, pxs = np.nonzero(petal_core)
                cy_p, cx_p = float(pys.mean()), float(pxs.mean())
                yy, xx = np.indices(luma.shape, dtype=np.float32)
                near_flower = np.hypot(xx - cx_p, yy - cy_p) < 42.0
                keep |= (alpha > 95.0) & near_flower & (luma > 0.48)
        keep = ndimage.binary_opening(ndimage.binary_closing(keep, iterations=1), iterations=1)
        edt_in = ndimage.distance_transform_edt(keep).astype(np.float32)
        edt_out = ndimage.distance_transform_edt(~keep).astype(np.float32)
        arr[..., 3] = np.clip(edt_in - edt_out + 0.55, 0.0, 1.0) * 255.0
        return decontaminate_rgba(arr.astype(np.uint8), alpha_cutoff=12)

    if filename in ("prop_stump_mossy_a.png", "prop_stump_cut_wood.png"):
        # Weather glowing cream cut-wood faces down to warm aged oak (`#8E704C..#AC8C62`) with crisp growth rings!
        not_moss = rgb[..., 1] < (rgb[..., 0] * 1.02 + 8.0)
        wood_w = np.clip((luma - 0.36) / 0.24, 0.0, 1.0) * not_moss
        luma_blur = ndimage.gaussian_filter(luma, sigma=3.0)
        ring_detail = np.clip((luma - luma_blur) * 2.2, -0.18, 0.16)
        aged_t = np.clip(0.45 + 0.35 * ((luma - 0.45) / 0.50) + ring_detail, 0.0, 1.0)[..., None]
        aged_oak = np.array([98.0, 74.0, 46.0], dtype=np.float32) + aged_t * np.array([62.0, 50.0, 34.0])
        rgb = rgb * (1.0 - wood_w[..., None]) + aged_oak * wood_w[..., None]
        dark_bark = (alpha > 60.0) & not_moss & (luma < 0.28)
        lift = np.power(np.clip(luma / 0.28, 0.0, 1.0), 0.62)[..., None]
        bark_warm = np.array([44.0, 31.0, 20.0], dtype=np.float32) + lift * np.array([56.0, 42.0, 26.0])
        rgb = np.where(dark_bark[..., None], rgb * 0.35 + bark_warm * 0.65, rgb)
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        return arr.astype(np.uint8)

    if filename == "canopy_palm_fan_a.png":
        # Re-grade frond colors into warm sunlit olive-jade (`04b6e064.jpg`, never neon mint-cyan!)
        yellow_t = np.clip((rgb[..., 0] - rgb[..., 1] * 0.65) / 95.0, 0.0, 1.0) * (alpha > 16.0)
        rgb[..., 0] = rgb[..., 1] * 0.66 + rgb[..., 0] * (0.28 - 0.10 * yellow_t)
        rgb[..., 1] *= 0.88 - 0.04 * yellow_t
        rgb[..., 2] = rgb[..., 2] * 0.56 + rgb[..., 1] * 0.06
        b1 = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=0.9) for c in range(3)], axis=-1)
        b2 = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=2.4) for c in range(3)], axis=-1)
        rgb = np.clip(rgb + (rgb - b1) * 0.52 + (rgb - b2) * 0.26, 0.0, 255.0)
        h, w = luma.shape
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
        rad = np.hypot(xx, yy)
        heart_ao = 1.0 - 0.34 * np.exp(-((rad / 0.24) ** 2))
        nw_sun = 0.86 + 0.24 * np.clip((-xx - yy) * 0.45 + 0.5, 0.0, 1.0)
        rgb *= (heart_ao * nw_sun)[..., None]
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        arr[..., 3] = np.clip((alpha - 24.0) / 0.90, 0.0, 255.0)
        return decontaminate_rgba(arr.astype(np.uint8), alpha_cutoff=12)

    if filename == "canopy_palm_cluster_b.png":
        # Harmonize cool dark fronds & dry tan fronds toward cohesive warm tropical olive-jade
        tan_frond = (alpha > 20.0) & (rgb[..., 0] > rgb[..., 1] * 0.96)
        olive_gold = np.stack([rgb[..., 0] * 0.86, rgb[..., 1] * 1.12, rgb[..., 2] * 0.78], axis=-1)
        rgb = np.where(tan_frond[..., None], rgb * 0.45 + olive_gold * 0.55, rgb)
        cool_frond = (alpha > 20.0) & (~tan_frond)
        warm_jade = np.stack([rgb[..., 0] * 1.18 + rgb[..., 1] * 0.14, rgb[..., 1] * 1.02, rgb[..., 2] * 0.76], axis=-1)
        rgb = np.where(cool_frond[..., None], warm_jade, rgb)
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        return arr.astype(np.uint8)

    if filename in ("understory_jungle_broadleaf_a.png", "understory_jungle_broadleaf_b.png"):
        # Tint stark chalky-white alocasia leaf veins into warm sunlit lime-olive ribs & enrich emerald blades!
        max_c = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        min_c = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        sat = (max_c - min_c) / np.maximum(max_c, 1.0)
        chalk_w = np.clip((luma - 0.36) / 0.28, 0.0, 1.0) * np.clip((0.42 - sat) / 0.30, 0.0, 1.0) * (alpha > 20.0)
        lime_rib = np.array([112.0, 144.0, 52.0], dtype=np.float32) * np.clip(luma / 0.68, 0.55, 1.08)[..., None]
        rgb = rgb * (1.0 - 0.84 * chalk_w[..., None]) + lime_rib * (0.84 * chalk_w[..., None])
        blade = (alpha > 20.0) & (chalk_w < 0.35)
        emerald = np.stack([rgb[..., 0] * 0.86 + 8.0, rgb[..., 1] * 1.12 + 12.0, rgb[..., 2] * 0.72], axis=-1)
        rgb = np.where(blade[..., None], rgb * 0.30 + emerald * 0.70, rgb)
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        return arr.astype(np.uint8)

    if filename in ("canopy_pine_snow_a.png", "canopy_pine_snow_b.png"):
        # Strip smoky translucent outer halo & 1-px white static dots; tint snow cool glacier-white!
        tight_a = np.clip((alpha - 138.0) / 72.0, 0.0, 1.0) * 255.0
        keep = keep_largest_components(tight_a > 24.0, max_count=1, min_area=400)
        tight_a = np.where(keep, tight_a, 0.0)
        max_c = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        min_c = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
        sat = (max_c - min_c) / np.maximum(max_c, 1.0)

        snow_raw = keep & (luma > 0.56) & (sat < 0.25)
        cohesive_snow = ndimage.binary_opening(snow_raw, structure=np.ones((3, 3), dtype=bool))
        static_specks = snow_raw & (~cohesive_snow)
        if static_specks.any():
            med_rgb = np.stack([ndimage.median_filter(rgb[..., c], size=5) for c in range(3)], axis=-1)
            pine_fallback = np.array([30.0, 54.0, 34.0], dtype=np.float32)
            rgb = np.where(static_specks[..., None], med_rgb * 0.55 + pine_fallback * 0.45, rgb)

        edt_in = ndimage.distance_transform_edt(keep).astype(np.float32)
        # Force outer 5px needle fringe (outside cohesive snow puffs) to crisp dark pine-needle green!
        outer_needle = keep & (~cohesive_snow) & (edt_in < 5.5) & (luma > 0.34)
        rgb = np.where(outer_needle[..., None], np.array([26.0, 48.0, 30.0], dtype=np.float32), rgb)

        # Tint cohesive snow clumps to cool glacier-white (`#D6E4F2 .. #F0F6FB`, zero clipped static)
        h, w = luma.shape
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
        nw_s = np.clip((-xx - yy) * 0.4 + 0.55, 0.0, 1.0)[..., None]
        glacier = np.array([204.0, 220.0, 238.0], dtype=np.float32) + nw_s * np.array([36.0, 26.0, 14.0])
        s_mix = ndimage.gaussian_filter(cohesive_snow.astype(np.float32), sigma=0.8)[..., None]
        rgb = rgb * (1.0 - 0.72 * s_mix) + glacier * (0.72 * s_mix)
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        arr[..., 3] = tight_a
        return decontaminate_rgba(arr.astype(np.uint8), alpha_cutoff=14)

    if filename == "canopy_oak_crown_a.png":
        # Lift pure-black interior holes to deep forest shadow & warm yellow specks into woodland olive
        black_hole = (alpha > 25.0) & (luma < 0.14)
        lift_w = np.clip((0.14 - luma) / 0.14, 0.0, 1.0)[..., None] * black_hole[..., None]
        rgb = rgb * (1.0 - 0.85 * lift_w) + np.array([26.0, 42.0, 20.0], dtype=np.float32) * (0.85 * lift_w)
        yellow_speck = (alpha > 25.0) & (luma > 0.44) & (rgb[..., 0] > rgb[..., 1] * 0.88)
        rgb[..., 0] = np.where(yellow_speck, rgb[..., 0] * 0.78, rgb[..., 0])
        rgb[..., 2] = np.where(yellow_speck, rgb[..., 2] * 0.86, rgb[..., 2])
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        return arr.astype(np.uint8)

    return rgba


def recolor_white_tree_to_deadwood(rgba: np.ndarray) -> np.ndarray:
    """Convert stark white/grey bare branch sprite (`treewhite.png`) into warm weathered bogwood/deadwood."""
    arr = rgba.astype(np.float32)
    luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
    c_dark = np.array([58.0, 46.0, 34.0], dtype=np.float32)
    c_light = np.array([138.0, 116.0, 90.0], dtype=np.float32)
    arr[..., :3] = c_dark + (c_light - c_dark) * np.power(np.clip(luma, 0.0, 1.0), 0.9)[..., None]
    return arr.astype(np.uint8)


def write_attributions(sprite_specs: list[SpriteSpec], palette_specs: list[PaletteSpec]) -> None:
    clut_lines = [
        "# Ground Clutter Asset Attributions",
        "",
        "Every ground clutter, understory, prop, and canopy sprite in `assets/terrain/clutter/` comes either from Zeta's redistributable local asset warehouse (`assets/library/`, confirmed redistributable by the Game Director on 2026-11-26) or from deterministic procedural synthesis in `tools/curate_terrain_assets.py` (released under CC0 1.0).",
        "",
        "| File | Tier | Source / License Attribution |",
        "|---|---|---|",
    ]
    for s in sorted(sprite_specs, key=lambda x: x.filename):
        clut_lines.append(f"| `{s.filename}` | `{s.tier}` | {s.attribution} |")
    (CLUTTER_DIR / "ATTRIBUTIONS.md").write_text("\n".join(clut_lines) + "\n", encoding="utf-8", newline="\n")

    pal_lines = [
        "# Terrain Palette Texture Attributions",
        "",
        "Every seamless `512x512` `RGBA8` ground texture in `assets/terrain/palette/` is built deterministically by `tools/curate_terrain_assets.py` from Zeta's redistributable local asset warehouse (`assets/library/textures/`, confirmed redistributable by the Game Director on 2026-11-26) combined with periodic procedural synthesis (CC0 1.0).",
        "",
        "| File | Ground Cover | Source / License Attribution |",
        "|---|---|---|",
    ]
    for p in sorted(palette_specs, key=lambda x: x.filename):
        gc = f"`{p.ground_cover}`" if p.ground_cover else "none (`clutter: false`)"
        pal_lines.append(f"| `{p.filename}` | {gc} | {p.attribution} |")
    (PALETTE_DIR / "ATTRIBUTIONS.md").write_text("\n".join(pal_lines) + "\n", encoding="utf-8", newline="\n")


def render_catalog_sheets(
    sprite_entries: list[dict],
    palette_entries: list[dict],
    catalog_out: Path,
) -> None:
    """Render comprehensive labeled visual catalog sheet PNG (plus high-zoom inspection sheets)."""
    catalog_out.parent.mkdir(parents=True, exist_ok=True)
    tier_order = [("canopy", "Canopies & Gnarled Root Trunks"), ("prop", "Mid-Scale Props: Boulders, Logs & Stumps"), ("understory", "Understory: Ferns, Shrubs, Cacti & Reeds"), ("decal", "Ground Decals & Micro-Clutter")]

    cols = 8
    cell_w, cell_h = 200, 212
    total_w = cols * cell_w + 32

    # Compute total height across 4 sprite tier sections + 1 palette 2x2-tiled section
    y_cursor = 48
    sec_layouts = []
    for tier_key, tier_title in tier_order:
        grp = [e for e in sprite_entries if e["tier"] == tier_key]
        rows = max(1, (len(grp) + cols - 1) // cols)
        sec_layouts.append((tier_title, grp, y_cursor, rows))
        y_cursor += 34 + rows * cell_h + 14

    pal_rows = (len(palette_entries) + cols - 1) // cols
    pal_y0 = y_cursor
    total_h = pal_y0 + 36 + pal_rows * cell_h + 24

    sheet = Image.new("RGB", (total_w, total_h), (28, 30, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (18, 14),
        f"Zeta Curated Painterly Battlemap Asset Catalog — {len(sprite_entries)} Clutter Sprites (4 Tiers) + {len(palette_entries)} Seamless 512x512 Ground Textures",
        fill=(248, 232, 196),
    )

    for tier_title, grp, sy, _ in sec_layouts:
        draw.text((18, sy + 6), f"=== {tier_title} ({len(grp)} sprites) ===", fill=(242, 206, 122))
        for idx, item in enumerate(grp):
            r, c = divmod(idx, cols)
            x0 = 16 + c * cell_w
            y0 = sy + 32 + r * cell_h
            # Split olive / warm-soil background to verify clean alpha edges
            draw.rectangle([x0 + 6, y0 + 28, x0 + 100, y0 + 202], fill=(60, 74, 42))
            draw.rectangle([x0 + 100, y0 + 28, x0 + 194, y0 + 202], fill=(122, 102, 78))

            p = REPO_ROOT / "assets" / item["texture"]
            with Image.open(p) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                scale = min(166 / max(w, 1), 166 / max(h, 1))
                nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                thumb = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
                sheet.paste(thumb, (x0 + 100 - nw // 2, y0 + 115 - nh // 2), thumb)

            stem = Path(item["texture"]).stem
            draw.text((x0 + 6, y0 + 2), stem[:25], fill=(238, 234, 224))
            draw.text(
                (x0 + 6, y0 + 14),
                f"{w}x{h} | {item['min_size_tiles']:.1f}-{item['max_size_tiles']:.1f}t",
                fill=(186, 198, 168),
            )

    draw.text(
        (18, pal_y0 + 6),
        f"=== Seamless 512x512 Ground Palette Textures — 2x2 Tiled Preview ({len(palette_entries)} textures) ===",
        fill=(242, 206, 122),
    )
    for idx, item in enumerate(palette_entries):
        r, c = divmod(idx, cols)
        x0 = 16 + c * cell_w
        y0 = pal_y0 + 32 + r * cell_h
        p = REPO_ROOT / "assets" / item["texture"]
        with Image.open(p) as im:
            tile86 = im.convert("RGB").resize((86, 86), Image.Resampling.LANCZOS)
            tiled = Image.new("RGB", (172, 172))
            tiled.paste(tile86, (0, 0))
            tiled.paste(tile86, (86, 0))
            tiled.paste(tile86, (0, 86))
            tiled.paste(tile86, (86, 86))
            sheet.paste(tiled, (x0 + 14, y0 + 30))
        draw.text((x0 + 12, y0 + 2), item["id"][:24], fill=(238, 234, 224))
        draw.text((x0 + 12, y0 + 14), f"{item['ground_cover'] or 'none'} r={item['recommended_tiles_per_repeat']}", fill=(186, 198, 168))

    sheet.save(catalog_out)

    # Save 36-sprite 100%-zoom inspection sheet covering ALL synthesized + repaired warehouse hero sprites!
    hero_names = [
        "canopy_gnarled_roots_a.png",
        "canopy_gnarled_roots_b.png",
        "canopy_temperate_billow_a.png",
        "canopy_temperate_billow_b.png",
        "canopy_jungle_emergent.png",
        "canopy_swamp_willow.png",
        "canopy_savanna_acacia.png",
        "canopy_oak_crown_a.png",
        "canopy_palm_fan_a.png",
        "canopy_pine_snow_a.png",
        "canopy_pine_snow_b.png",
        "prop_boulder_snow_cluster.png",
        "prop_boulder_stepped_slate_a.png",
        "prop_boulder_stepped_mossy_b.png",
        "prop_boulder_sandstone_mesa_a.png",
        "prop_boulder_sandstone_crag_b.png",
        "prop_boulder_snow_crag_a.png",
        "prop_boulder_coastal_wet_a.png",
        "prop_log_mossy_fallen_a.png",
        "prop_log_hollow_mossy_b.png",
        "prop_log_mossy_bark.png",
        "prop_log_deadwood.png",
        "prop_stump_mossy_a.png",
        "understory_coastal_driftwood.png",
        "understory_fern_fronds_a.png",
        "understory_bracken_bed_b.png",
        "understory_tundra_heather.png",
        "understory_swamp_cattails_b.png",
        "understory_desert_cactus_barrel.png",
        "understory_desert_prickly_pear.png",
        "decal_lilypads_blossom.png",
        "decal_mushrooms_toadstools.png",
        "decal_snowdrift_wind.png",
        "decal_ice_fractured.png",
        "decal_moss_pillow_cluster.png",
        "decal_wildflowers_forgetmenot.png",
    ]
    ff_im = Image.open(PALETTE_DIR / "forest_floor.png").convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    dirt_im = Image.open(PALETTE_DIR / "dirt.png").convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    snow_im = Image.open(PALETTE_DIR / "snow.png").convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    slate_im = Image.open(PALETTE_DIR / "rock_slate.png").convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    swamp_im = Image.open(PALETTE_DIR / "swamp.png").convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
    hcols = 6
    hrows = (len(hero_names) + hcols - 1) // hcols
    hcw, hch = 340, 360
    hsheet = Image.new("RGB", (hcols * hcw + 20, hrows * hch + 20), (32, 34, 28))
    hdraw = ImageDraw.Draw(hsheet)
    for idx, fn in enumerate(hero_names):
        r, c = divmod(idx, hcols)
        x0, y0 = 10 + c * hcw, 10 + r * hch
        if any(k in fn for k in ("snow", "ice")):
            bg_l, bg_r = snow_im, slate_im
        elif any(k in fn for k in ("lilypads", "swamp", "cattails")):
            bg_l, bg_r = swamp_im, ff_im
        else:
            bg_l, bg_r = ff_im, dirt_im
        hsheet.paste(bg_l.crop((0, 0, 160, 320)), (x0 + 10, y0 + 30))
        hsheet.paste(bg_r.crop((160, 0, 320, 320)), (x0 + 170, y0 + 30))
        with Image.open(CLUTTER_DIR / fn) as sp:
            rgba = sp.convert("RGBA")
            w, h = rgba.size
            scale = min(304 / max(w, 1), 304 / max(h, 1), 1.0)
            nw, nh = int(w * scale), int(h * scale)
            sp_r = rgba.resize((nw, nh), Image.Resampling.LANCZOS) if scale < 1.0 else rgba
            hsheet.paste(sp_r, (x0 + 170 - nw // 2, y0 + 190 - nh // 2), sp_r)
        hdraw.text((x0 + 10, y0 + 8), f"{fn} ({w}x{h})", fill=(248, 234, 200))
    hsheet.save(catalog_out.with_name("hero_sprites_100pct_inspection.png"))

    # Palette 2x2 zoom sheet
    pcols = 6
    prows = (len(palette_entries) + pcols - 1) // pcols
    pcw, pch = 276, 296
    psheet = Image.new("RGB", (pcols * pcw + 20, prows * pch + 20), (24, 24, 22))
    pdraw = ImageDraw.Draw(psheet)
    for idx, item in enumerate(palette_entries):
        r, c = divmod(idx, pcols)
        x0, y0 = 10 + c * pcw, 10 + r * pch
        p = REPO_ROOT / "assets" / item["texture"]
        with Image.open(p) as im:
            t128 = im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
            tiled = Image.new("RGB", (256, 256))
            tiled.paste(t128, (0, 0))
            tiled.paste(t128, (128, 0))
            tiled.paste(t128, (0, 128))
            tiled.paste(t128, (128, 128))
            psheet.paste(tiled, (x0 + 10, y0 + 30))
        pdraw.line([(x0 + 10 + 128, y0 + 26), (x0 + 10 + 128, y0 + 30)], fill=(230, 90, 70), width=2)
        pdraw.line([(x0 + 6, y0 + 30 + 128), (x0 + 10, y0 + 30 + 128)], fill=(230, 90, 70), width=2)
        pdraw.text((x0 + 10, y0 + 8), f"{item['id']} ({item['ground_cover'] or 'none'})", fill=(245, 232, 200))
    psheet.save(catalog_out.with_name("palette_2x2_seamless_inspection.png"))


def polish_decal_borders_in_place() -> None:
    """Eliminate rectangular crop edges on warehouse ground decals."""
    border_decals = [
        ("decal_moss_patch_a.png", 3101),
        ("decal_moss_patch_b.png", 3102),
        ("decal_leaves_autumn_a.png", 3103),
        ("decal_leaves_russet_b.png", 3104),
        ("decal_swamp_duckweed.png", 3105),
        ("decal_clover_lush_a.png", 3106),
    ]
    for fname, seed in border_decals:
        p = CLUTTER_DIR / fname
        if not p.exists():
            continue
        rgba = np.asarray(Image.open(p).convert("RGBA"), dtype=np.float32)
        h, w = rgba.shape[:2]
        sz = max(h, w)
        warp = warped_fbm(sz, seed=seed, min_freq=3, max_freq=18, warp_px=16.0)[:h, :w]
        tuft = periodic_fbm(sz, min_freq=7, max_freq=42, beta=1.55, seed=seed + 17)[:h, :w]
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
        ang = np.arctan2(yy, xx)
        r = np.hypot(xx, yy)
        lobes = 0.78 + 0.10 * np.cos(ang * 5.0 + 0.6) + 0.06 * np.cos(ang * 9.0 - 0.8) + 0.24 * (warp - 0.5)
        organ_a = np.clip((lobes - r) / 0.22, 0.0, 1.0) * (0.82 + 0.18 * tuft)
        rgba[..., 3] *= organ_a

        cleaned = decontaminate_rgba(np.clip(rgba, 0, 255).astype(np.uint8), alpha_cutoff=8)
        Image.fromarray(cleaned, mode="RGBA").save(p)


def polish_palette_brushstrokes_in_place(rebuild_ocean: bool = False) -> None:
    """Preserve k=3..10 gouache washes while attenuating k>=14 2-4px pixel grain into velvety washes."""
    n = PALETTE_SIZE
    ky = np.fft.fftfreq(n) * n
    kx = np.fft.rfftfreq(n) * n
    gx, gy = np.meshgrid(kx, ky)
    k = np.hypot(gx, gy)
    log_k = np.log2(np.maximum(k, 1.0))
    gouache_bell = np.exp(-0.5 * ((log_k - math.log2(6.0)) / 0.85) ** 2).astype(np.float32)
    gouache_bell[0, 0] = 0.0
    t_hi_silky = np.clip((k - 13.0) / (28.0 - 13.0), 0.0, 1.0).astype(np.float32)
    smooth_hi_silky = t_hi_silky * t_hi_silky * (3.0 - 2.0 * t_hi_silky)
    # Tactile filter preserves `4..28 px` (`k = 18..108`) fibers/facets while damping `<= 3 px` (`k >= 112`) pixel static
    t_hi_tactile = np.clip((k - 108.0) / (156.0 - 108.0), 0.0, 1.0).astype(np.float32)
    smooth_hi_tactile = t_hi_tactile * t_hi_tactile * (3.0 - 2.0 * t_hi_tactile)

    silky_ids = {
        "sand_desert",
        "sand_dunes",
        "sand_beach",
        "beach_wet",
        "snow",
        "rock_snow",
        "swamp",
        "ice",
        "water_shallow",
    }

    for pspec in PALETTE_SPECS:
        dst = PALETTE_DIR / pspec.filename
        if not dst.exists():
            continue
        if pspec.id == "water_ocean" and not rebuild_ocean:
            continue

        arr = np.asarray(Image.open(dst).convert("RGBA"), dtype=np.float32)
        rgb = arr[..., :3].copy()

        luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
        dx_l = np.roll(luma, -2, axis=1) - np.roll(luma, 2, axis=1)
        dy_l = np.roll(luma, -2, axis=0) - np.roll(luma, 2, axis=0)
        cur_grad = float(np.sqrt(np.mean(dx_l * dx_l + dy_l * dy_l)))

        if pspec.id in silky_ids:
            max_g2 = 0.024 if pspec.id in ("snow", "rock_snow", "swamp", "mud") else 0.032
            if cur_grad > max_g2:
                mean_rgb = rgb.mean(axis=(0, 1), keepdims=True)
                ratio_hi = float(np.clip(max_g2 / max(cur_grad, 1e-4), 0.30, 0.55))
                filt = (1.0 + 0.04 * gouache_bell) * ((1.0 - smooth_hi_silky) + ratio_hi * smooth_hi_silky)
                for c in range(3):
                    sp_c = np.fft.rfft2(rgb[..., c] - mean_rgb[0, 0, c])
                    rgb[..., c] = mean_rgb[0, 0, c] + np.fft.irfft2(sp_c * filt, s=(n, n)).astype(np.float32)
        else:
            # Attenuate only 1-2.5 px (`k >= 108`) salt-and-pepper static; keep `4..28 px` brushwork intact!
            mean_rgb = rgb.mean(axis=(0, 1), keepdims=True)
            filt = (1.0 + 0.03 * gouache_bell) * ((1.0 - smooth_hi_tactile) + 0.25 * smooth_hi_tactile)
            for c in range(3):
                sp_c = np.fft.rfft2(rgb[..., c] - mean_rgb[0, 0, c])
                rgb[..., c] = mean_rgb[0, 0, c] + np.fft.irfft2(sp_c * filt, s=(n, n)).astype(np.float32)

        if "grass" in pspec.id or "forest_floor" in pspec.id:
            rgb_c = np.clip(rgb, 0.0, 255.0)
            cmax = rgb_c.max(axis=-1, keepdims=True)
            cmin = rgb_c.min(axis=-1, keepdims=True)
            sat = (cmax - cmin) / np.maximum(cmax, 1.0)
            excess = np.clip(sat - 0.58, 0.0, 1.0)
            target_sat = np.where(sat > 0.58, 0.58 + excess * 0.28, sat)
            scale_s = np.where(sat > 1e-4, target_sat / np.maximum(sat, 1e-4), 1.0)
            lum_px = (0.2126 * rgb_c[..., 0:1] + 0.7152 * rgb_c[..., 1:2] + 0.0722 * rgb_c[..., 2:3])
            rgb = lum_px + (rgb_c - lum_px) * scale_s

        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        arr[..., 3] = 255.0
        Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(dst)


def cmd_build(args: argparse.Namespace) -> int:
    CLUTTER_DIR.mkdir(parents=True, exist_ok=True)
    PALETTE_DIR.mkdir(parents=True, exist_ok=True)

    wh = Path(args.warehouse) if args.warehouse else DEFAULT_WAREHOUSE
    try:
        wh_ok = (wh / "manifest.json").exists()
    except PermissionError:
        wh_ok = False
    if not wh_ok:
        try:
            if (FALLBACK_WAREHOUSE / "manifest.json").exists():
                wh = FALLBACK_WAREHOUSE
                wh_ok = True
        except PermissionError:
            wh_ok = False

    stage_dir = Path(args.stage_dir) if args.stage_dir else None
    resolver = WarehouseResolver(wh if wh_ok else None, stage_dir)

    rock_grain = resolver.try_load_rgb("textures/terrain/rock/gray/vuklek.png")
    if rock_grain is None and (PALETTE_DIR / "rock_gray.png").exists():
        rock_grain = np.asarray(Image.open(PALETTE_DIR / "rock_gray.png").convert("RGB"), dtype=np.uint8)
    sprite_specs = build_sprite_specs(rock_grain)

    only_sprites_set = {
        s.strip() for s in getattr(args, "only_sprites", "").split(",") if s.strip()
    }

    sprite_manifest: list[dict] = []
    if args.palette_only:
        print("[1/4] --palette-only set: leaving clutter sprites untouched...", flush=True)
        for spec in sprite_specs:
            dst = CLUTTER_DIR / spec.filename
            w, h = Image.open(dst).size if dst.exists() else (0, 0)
            sprite_manifest.append(
                {
                    "id": Path(spec.filename).stem,
                    "path": f"assets/terrain/clutter/{spec.filename}",
                    "texture": f"terrain/clutter/{spec.filename}",
                    "pixel_size": [int(w), int(h)],
                    "tier": spec.tier,
                    "min_size_tiles": spec.min_size_tiles,
                    "max_size_tiles": spec.max_size_tiles,
                    "rotatable": spec.rotatable,
                    "casts_shadow": spec.casts_shadow,
                    "biomes": spec.biomes,
                    "source_kind": spec.source_kind,
                    "preserved_existing": spec.source_kind == "existing",
                }
            )
    else:
        print(f"[1/4] Building & cleaning {len(sprite_specs)} battlemap clutter sprites...", flush=True)
        for spec in sprite_specs:
            dst = CLUTTER_DIR / spec.filename
            reuse_this = (
                args.reuse_built
                or (args.synth_only and spec.source_kind != "synthesized")
                or (bool(only_sprites_set) and spec.filename not in only_sprites_set)
            )
            if reuse_this and dst.exists():
                with Image.open(dst) as im:
                    w, h = im.size
            elif spec.source_kind == "existing":
                rgba = np.asarray(Image.open(dst).convert("RGBA"), dtype=np.uint8)
                cleaned = decontaminate_rgba(rgba, alpha_cutoff=8)
                Image.fromarray(cleaned, mode="RGBA").save(dst)
                h, w = cleaned.shape[:2]
            elif spec.source_kind == "warehouse":
                try:
                    raw = resolver.load_rgba(spec.warehouse_rel)
                except FileNotFoundError:
                    if dst.exists():
                        raw = np.asarray(Image.open(dst).convert("RGBA"), dtype=np.uint8)
                    else:
                        raise
                if spec.recolor_deadwood:
                    raw = recolor_white_tree_to_deadwood(raw)
                raw = clean_warehouse_sprite(spec.filename, raw)
                trimmed = trim_and_fit_rgba(raw, max_dim=spec.max_dim, pad_frac=0.05)
                styled = harmonize_painterly_sprite(
                    trimmed,
                    sat_scale=spec.sat_scale,
                    val_scale=spec.val_scale,
                    gamma=spec.gamma,
                    warm_shift=spec.warm_shift,
                    ink_strength=spec.ink_strength,
                )
                Image.fromarray(styled, mode="RGBA").save(dst)
                h, w = styled.shape[:2]
            else:
                assert spec.generator is not None
                gen = spec.generator()
                Image.fromarray(gen, mode="RGBA").save(dst)
                h, w = gen.shape[:2]

            sprite_manifest.append(
                {
                    "id": Path(spec.filename).stem,
                    "path": f"assets/terrain/clutter/{spec.filename}",
                    "texture": f"terrain/clutter/{spec.filename}",
                    "pixel_size": [int(w), int(h)],
                    "tier": spec.tier,
                    "min_size_tiles": spec.min_size_tiles,
                    "max_size_tiles": spec.max_size_tiles,
                    "rotatable": spec.rotatable,
                    "casts_shadow": spec.casts_shadow,
                    "biomes": spec.biomes,
                    "source_kind": spec.source_kind,
                    "preserved_existing": spec.source_kind == "existing",
                }
            )

        if not (args.reuse_built or args.synth_only or bool(only_sprites_set)):
            polish_decal_borders_in_place()

    print(f"[2/4] Building {len(PALETTE_SPECS)} seamless 512x512 RGBA8 ground palette textures...", flush=True)
    for pspec in PALETTE_SPECS:
        dst = PALETTE_DIR / pspec.filename
        if (args.reuse_built or args.synth_only or bool(only_sprites_set)) and dst.exists() and not args.palette_only:
            continue
        if pspec.id == "water_ocean" and dst.exists() and not args.rebuild_ocean:
            continue
        ta = resolver.try_load_rgb(pspec.tex_a_rel)
        tb = resolver.try_load_rgb(pspec.tex_b_rel)
        im = build_seamless_palette_texture(pspec.id, seed=pspec.seed, base_tex_a=ta, base_tex_b=tb)
        assert im.size == (PALETTE_SIZE, PALETTE_SIZE) and im.mode == "RGBA"
        im.save(dst)

    if args.palette_only or args.polish_assets or not (args.reuse_built or args.synth_only or bool(only_sprites_set)):
        print("[2.5/4] Polishing periodic palette brushstrokes across ground textures...", flush=True)
        polish_palette_brushstrokes_in_place(rebuild_ocean=args.rebuild_ocean)

    palette_manifest: list[dict] = []
    max_seam_ratio = 0.0
    for pspec in PALETTE_SPECS:
        dst = PALETTE_DIR / pspec.filename
        im = Image.open(dst).convert("RGBA")

        arr = np.asarray(im, dtype=np.float32)[..., :3]
        lr = float(np.abs(arr[:, 0, :] - arr[:, -1, :]).mean())
        tb_s = float(np.abs(arr[0, :, :] - arr[-1, :, :]).mean())
        adj = float((np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean() + np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean()) * 0.5)
        sratio = max(lr, tb_s) / (adj + 1e-4)
        max_seam_ratio = max(max_seam_ratio, sratio)

        palette_manifest.append(
            {
                "id": pspec.id,
                "path": f"assets/terrain/palette/{pspec.filename}",
                "texture": f"terrain/palette/{pspec.filename}",
                "pixel_size": [PALETTE_SIZE, PALETTE_SIZE],
                "format": "RGBA8",
                "ground_cover": pspec.ground_cover,
                "recommended_tiles_per_repeat": pspec.recommended_tiles_per_repeat,
                "clutter": pspec.clutter,
                "biomes": pspec.biomes,
                "in_current_palette_json": pspec.is_existing,
                "seam_ratio": round(sratio, 3),
            }
        )
    print(f"  -> Max palette seam_ratio across all {len(PALETTE_SPECS)} textures: {max_seam_ratio:.3f}", flush=True)

    if not args.palette_only:
        print("[3/4] Writing ATTRIBUTIONS.md and curated_assets_manifest.json...", flush=True)
        write_attributions(sprite_specs, PALETTE_SPECS)

    if args.manifest_out:
        mpath = Path(args.manifest_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "summary": {
                "total_sprites": len(sprite_manifest),
                "by_tier": {
                    t: sum(1 for s in sprite_manifest if s["tier"] == t)
                    for t in ("decal", "understory", "prop", "canopy")
                },
                "total_palette_textures": len(palette_manifest),
                "existing_palette_upgraded": sum(1 for p in palette_manifest if p["in_current_palette_json"]),
                "new_palette_variants": sum(1 for p in palette_manifest if not p["in_current_palette_json"]),
                "biomes_covered": sorted({b for s in sprite_manifest for b in s["biomes"]}),
            },
            "sprites": sprite_manifest,
            "palette_textures": palette_manifest,
        }
        mpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    if args.catalog_sheet:
        print("[4/4] Rendering visual catalog & 100%-zoom inspection sheets...", flush=True)
        render_catalog_sheets(sprite_manifest, palette_manifest, Path(args.catalog_sheet))

    print("Done!", flush=True)
    return 0


def cmd_sheets(args: argparse.Namespace) -> int:
    """Render candidate contact sheets directly from `--warehouse`."""
    wh = Path(args.warehouse) if args.warehouse else DEFAULT_WAREHOUSE
    if not (wh / "manifest.json").exists() and (FALLBACK_WAREHOUSE / "manifest.json").exists():
        wh = FALLBACK_WAREHOUSE
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((wh / "manifest.json").read_text(encoding="utf-8"))
    nature = [a for a in manifest["assets"] if a.get("category") == "nature" and a.get("ext", "").lower() == ".png"]
    nature.sort(key=lambda a: (a.get("subcategory", ""), -a.get("size_bytes", 0)))

    cols = 8
    sample = nature[:64]
    rows = max(1, (len(sample) + cols - 1) // cols)
    cw, ch = 200, 212
    sheet = Image.new("RGB", (cols * cw + 20, rows * ch + 40), (28, 30, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), f"Warehouse Nature Candidates ({len(sample)} shown of {len(nature)})", fill=(245, 232, 196))
    for i, a in enumerate(sample):
        r, c = divmod(i, cols)
        x0, y0 = 10 + c * cw, 36 + r * ch
        draw.rectangle([x0 + 6, y0 + 26, x0 + 100, y0 + 198], fill=(58, 68, 44))
        draw.rectangle([x0 + 100, y0 + 26, x0 + 194, y0 + 198], fill=(152, 148, 140))
        rel = a["path"][len("library/") :] if a["path"].startswith("library/") else a["path"]
        p = wh / rel
        if p.exists():
            with Image.open(p) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                sc = min(164 / max(w, 1), 164 / max(h, 1))
                thumb = rgba.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
                sheet.paste(thumb, (x0 + 100 - thumb.width // 2, y0 + 112 - thumb.height // 2), thumb)
        draw.text((x0 + 6, y0 + 6), Path(a["path"]).stem[:24], fill=(235, 232, 224))
    sheet.save(out_dir / "warehouse_candidates_sheet.png")
    print(f"Saved {out_dir / 'warehouse_candidates_sheet.png'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate and synthesize Zeta terrain battlemap assets.")
    sub = parser.add_subparsers(dest="cmd")

    p_build = sub.add_parser("build", help="Build curated clutter sprites, seamless palette textures, and manifest.")
    p_build.add_argument("--warehouse", type=str, default="", help="Path to assets/library")
    p_build.add_argument("--stage-dir", type=str, default="", help="Optional staged candidate cache dir")
    p_build.add_argument("--manifest-out", type=str, default="", help="Output path for curated_assets_manifest.json")
    p_build.add_argument("--catalog-sheet", type=str, default="", help="Output path for full visual catalog sheet PNG")
    p_build.add_argument("--reuse-built", action="store_true", help="Reuse already-built PNGs on disk when writing manifest and catalog sheets")
    p_build.add_argument("--synth-only", action="store_true", help="Regenerate synthesized sprites while reusing warehouse and palette PNGs on disk")
    p_build.add_argument("--only-sprites", type=str, default="", help="Comma-separated list of sprite filenames to regenerate without touching other sprites or palettes")
    p_build.add_argument("--palette-only", action="store_true", help="Rebuild only the 512x512 ground palette textures without touching clutter sprites")
    p_build.add_argument("--rebuild-ocean", action="store_true", help="Also regenerate water_ocean.png instead of preserving the existing isotropic texture")
    p_build.add_argument("--polish-assets", action="store_true", help="Feather rectangular warehouse decals and polish periodic palette brushstrokes")

    p_sheets = sub.add_parser("sheets", help="Render candidate contact sheets from warehouse.")
    p_sheets.add_argument("--warehouse", type=str, default="", help="Path to assets/library")
    p_sheets.add_argument("--out-dir", type=str, required=True, help="Output directory for contact sheets")

    args = parser.parse_args()
    if args.cmd == "sheets":
        return cmd_sheets(args)
    if args.cmd is None:
        args = parser.parse_args(["build"])
    return cmd_build(args)


if __name__ == "__main__":
    raise SystemExit(main())
