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


def warped_fbm(size: int, seed: int, min_freq: int = 2, max_freq: int = 64, warp_px: float = 18.0) -> np.ndarray:
    """Domain-warped periodic fBm for organic painterly variation."""
    base = periodic_fbm(size, min_freq=min_freq, max_freq=max_freq, beta=1.65, seed=seed)
    wx = (periodic_fbm(size, min_freq=2, max_freq=16, beta=1.9, seed=seed + 101) - 0.5) * 2.0 * warp_px
    wy = (periodic_fbm(size, min_freq=2, max_freq=16, beta=1.9, seed=seed + 202) - 0.5) * 2.0 * warp_px
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    coords = np.array([(yy + wy) % size, (xx + wx) % size])
    warped = ndimage.map_coordinates(base, coords, order=1, mode="wrap")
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
            np.array([18.0, 31.0, 13.0]),
            np.array([50.0, 82.0, 30.0]),
            np.array([88.0, 122.0, 42.0]),
            np.array([132.0, 160.0, 56.0]),
        ),
        "temperate_emerald": (
            np.array([16.0, 32.0, 16.0]),
            np.array([42.0, 78.0, 33.0]),
            np.array([76.0, 116.0, 44.0]),
            np.array([118.0, 152.0, 56.0]),
        ),
        "jungle_emergent": (
            np.array([15.0, 33.0, 16.0]),
            np.array([38.0, 86.0, 35.0]),
            np.array([74.0, 124.0, 44.0]),
            np.array([120.0, 160.0, 52.0]),
        ),
        "swamp_willow": (
            np.array([20.0, 31.0, 15.0]),
            np.array([54.0, 74.0, 32.0]),
            np.array([86.0, 106.0, 42.0]),
            np.array([118.0, 136.0, 54.0]),
        ),
        "savanna_acacia": (
            np.array([28.0, 34.0, 15.0]),
            np.array([74.0, 86.0, 31.0]),
            np.array([110.0, 116.0, 43.0]),
            np.array([148.0, 146.0, 58.0]),
        ),
    }
    c_deep, c_mid, c_bright, c_sun = [x.astype(np.float32) for x in palettes[style]]

    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)

    fine_grain = periodic_fbm(size, min_freq=14, max_freq=64, beta=1.50, seed=seed + 17)
    macro_warp = warped_fbm(size, seed=seed + 11, min_freq=2, max_freq=7, warp_px=16.0)
    global_nw = np.clip((-(xx - cx) - (yy - cy)) / (size * 0.68) * 0.5 + 0.5, 0.0, 1.0)

    # 1. Deep woodland shadow foliage bed + gnarled wooden limbs so natural dark shadow gaps peek between branchlets!
    n_arms = 5 if style == "savanna_acacia" else 6
    arm_base = float(rng.uniform(0, 2 * math.pi))
    bough_centers: list[tuple[float, float, float, float]] = []
    core_field = np.full((size, size), -99.0, dtype=np.float32)

    for ai in range(n_arms):
        ang = arm_base + ai * (2.0 * math.pi / n_arms) + float(rng.uniform(-0.24, 0.24))
        arm_len = size * float(rng.uniform(0.26, 0.36))
        # Draw woody limb
        ts = np.linspace(0.0, 1.0, 48)
        bx_l = cx + np.cos(ang + 0.24 * np.sin(ts * 3.0)) * (ts * arm_len * 0.90)
        by_l = cy + np.sin(ang + 0.24 * np.sin(ts * 3.0)) * (ts * arm_len * 0.90)
        bw_l = (11.5 if style == "savanna_acacia" else 9.0) * (1.0 - ts * 0.75) + 1.6
        dist_l = np.hypot(xx[..., None] - bx_l[None, None, ::2], yy[..., None] - by_l[None, None, ::2])
        bmask = (dist_l / bw_l[None, None, ::2]).min(axis=-1) < 1.0
        b_col = np.array([52.0, 39.0, 26.0], dtype=np.float32) * (0.75 + 0.40 * fine_grain[..., None])
        rgb = np.where(bmask[..., None], b_col, rgb)
        height = np.maximum(height, np.where(bmask, 0.20, 0.0))
        mask |= bmask

        # 3 bough domes along each arm (outer, mid, inner)
        for frac, r_sc, h_b in [(0.90, 0.135, 0.36), (0.58, 0.145, 0.62), (0.26, 0.125, 0.84)]:
            if style == "savanna_acacia" and frac < 0.35:
                frac = float(rng.uniform(0.42, 0.76))
            ja = ang + float(rng.uniform(-0.30, 0.30))
            bcx = cx + math.cos(ja) * (arm_len * frac)
            bcy = cy + math.sin(ja) * (arm_len * frac)
            brad = size * r_sc * float(rng.uniform(0.86, 1.14))
            bough_centers.append((bcx, bcy, brad, h_b))
            core_d = np.hypot(xx - bcx + (macro_warp - 0.5) * 18.0, yy - bcy + (macro_warp - 0.5) * 18.0)
            core_field = np.maximum(core_field, 1.0 - core_d / (brad * 0.64))

    # Soft dark interior foliage under-shadow mass (porous so outer edge is 100% individual leaves!)
    under_mask = (core_field + 0.24 * (fine_grain - 0.5)) > 0.08
    if style == "savanna_acacia":
        under_mask &= np.hypot(xx - cx, yy - cy) > size * 0.08
    rgb = np.where(under_mask[..., None] & (~mask[..., None]), c_deep * (0.75 + 0.35 * fine_grain[..., None]), rgb)
    height = np.where(under_mask & (~mask), 0.22, height)
    mask |= under_mask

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
                ink = np.maximum(ink, np.clip(1.4 - fedt, 0.0, 1.0) * fmask * 0.52)
                mask |= fmask

    # 3. Generate ~440 overlapping botanical compound leaf-branchlets grouped around the 18 bough domes!
    # Every single bough's silhouette AND interior (NW and SE!) is built out of real pointed/rounded leaf clusters
    # with dark inter-branchlet shadow gaps peeking naturally between them (matching `canopy_oak_crown_a.png`)!
    branchlets: list[tuple[float, float, float, float, float, float, float, float]] = []
    n_per_bough = 24 if style != "savanna_acacia" else 20
    for bcx, bcy, brad, b_elev in bough_centers:
        for _ in range(n_per_bough):
            r_frac = float(np.sqrt(rng.uniform(0.0, 1.05)))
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
            blen = float(rng.uniform(24.0, 40.0) * (0.85 if style == "savanna_acacia" else 1.0))
            bwid = blen * (0.36 if style == "swamp_willow" else (0.58 if style == "jungle_emergent" else 0.50))
            dome_h = math.sqrt(max(0.0, 1.0 - min(r_frac, 1.0) ** 2))
            loc_nw_b = float(np.clip((-(lx_p - bcx) - (ly_p - bcy)) / max(brad * 1.5, 1.0) * 0.5 + 0.5, 0.0, 1.0))
            glob_nw_b = float(np.clip((-(lx_p - cx) - (ly_p - cy)) / (size * 0.65) * 0.5 + 0.5, 0.0, 1.0))
            z_sort = 0.52 * b_elev + 0.28 * dome_h + 0.12 * loc_nw_b + float(rng.uniform(-0.10, 0.10))
            light_val = float(
                np.clip(
                    0.18 + 0.28 * b_elev + 0.20 * dome_h + 0.20 * loc_nw_b + 0.18 * glob_nw_b + rng.uniform(-0.10, 0.10),
                    0.04,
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
        # `u` runs from `-0.5 * blen` (stem base) to `+0.5 * blen` (leaf tip)
        u = (dx * ca + dy * sa) / blen + 0.5
        v = (-dx * sa + dy * ca)
        # Forward-swept paired oak/ash leaflets + terminal tip leaflet!
        u_swept = u - 0.24 * (np.abs(v) / max(bwid, 1.0))
        in_u = (u > 0.0) & (u < 1.02)
        env = bwid * (np.maximum(np.sin(np.clip(u, 0.0, 1.0) * math.pi), 0.0) ** 0.78)
        lobe = 0.30 + 0.70 * np.sqrt(np.clip(0.5 + 0.5 * np.cos(u_swept * 2.0 * math.pi * n_pairs + ph * 0.2), 0.0, 1.0))
        tip_cap = bwid * 0.42 * np.sqrt(np.clip(1.0 - ((u - 0.86) / 0.16) ** 2, 0.0, 1.0))
        reach = np.maximum(env * lobe, tip_cap) * (0.90 + 0.18 * fine_grain[y0:y1, x0:x1])
        lmask = in_u & (np.abs(v) < reach)
        if not lmask.any():
            continue

        # Cast crisp 3px SE inter-leaf occlusion onto underlying branchlets (creates rich dark woodland depth!)
        sh_dx = dx - 3.0
        sh_dy = dy - 3.4
        sh_u = (sh_dx * ca + sh_dy * sa) / blen + 0.5
        sh_v = (-sh_dx * sa + sh_dy * ca)
        sh_m = (sh_u > 0.0) & (sh_u < 1.02) & (np.abs(sh_v) < reach * 1.05) & (~lmask) & mask[y0:y1, x0:x1]
        rgb[y0:y1, x0:x1] = np.where(sh_m[..., None], rgb[y0:y1, x0:x1] * 0.64, rgb[y0:y1, x0:x1])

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
        l_ink = rim.astype(np.float32) * (0.22 + 0.36 * se_px)

        rgb[y0:y1, x0:x1] = np.where(lmask[..., None], lcol, rgb[y0:y1, x0:x1])
        lh = 0.26 + 0.58 * np.clip(z_s, 0.0, 1.1) + 0.08 * np.clip(ledt / 4.0, 0.0, 1.0)
        height[y0:y1, x0:x1] = np.where(lmask, lh, height[y0:y1, x0:x1])
        ink[y0:y1, x0:x1] = np.where(lmask, l_ink, ink[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] |= lmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.22, outer_ink_px=1.6, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.04)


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

        c_shd = np.array([30.0, 48.0, 26.0], dtype=np.float32)
        c_mid = np.array([68.0, 98.0, 50.0], dtype=np.float32)
        c_sun = np.array([118.0, 148.0, 76.0], dtype=np.float32)
        t_c = np.clip(0.46 * nw_globe + 0.38 * rib_wave + 0.16 * dome + 0.14 * (warp - 0.5), 0.0, 1.0)[..., None]
        gcol = np.where(t_c < 0.5, c_shd + (c_mid - c_shd) * (t_c * 2.0), c_mid + (c_sun - c_mid) * ((t_c - 0.5) * 2.0))
        # Dark recessed center crown & deep rib troughs
        crown_ao = np.clip(d / (grad * 0.28), 0.55, 1.0)[..., None]
        gcol *= crown_ao

        # Crisp pale-straw needle clusters along rib crests
        for ri in range(n_ribs):
            ra = ri * (2.0 * math.pi / n_ribs)
            for rf in (0.42, 0.68, 0.88):
                sx = gx + math.cos(ra) * grad * rf
                sy = gy + math.sin(ra) * grad * rf
                sdx, sdy = xx - sx, yy - sy
                sd = np.hypot(sdx, sdy)
                sang = np.arctan2(sdy, sdx)
                sp = (sd < 4.2 * (0.32 + 0.68 * np.power(np.abs(np.cos(sang * 3.0 + ri)), 1.6))) & gmask
                gcol = np.where(sp[..., None], gcol * 0.42 + np.array([196.0, 178.0, 126.0], dtype=np.float32) * 0.58, gcol)

        if has_bloom:
            # Small muted desert-rose / ochre crown bud (never a giant neon starfish!)
            bd = np.hypot(xx - gx, yy - gy)
            bang = np.arctan2(yy - gy, xx - gx)
            petal1 = grad * 0.15 * (0.82 + 0.18 * np.cos(bang * 6.0 + 0.4))
            petal2 = grad * 0.08 * (0.85 + 0.15 * np.cos(bang * 5.0))
            bm1, bm2 = bd < petal1, bd < petal2
            gcol = np.where(bm1[..., None], np.array([168.0, 84.0, 54.0], dtype=np.float32) * (0.82 + 0.28 * nw_globe[..., None]), gcol)
            gcol = np.where(bm2[..., None], np.array([196.0, 148.0, 66.0], dtype=np.float32), gcol)
            gh = np.where(bm1, gh + 0.10, gh)

        gedt = ndimage.distance_transform_edt(gmask).astype(np.float32)
        rib_ink = np.clip((0.18 - rib_wave) * 3.8, 0.0, 0.62) * gmask * (d > grad * 0.20)
        g_ink = np.maximum(np.clip(2.0 - gedt, 0.0, 1.0) * gmask * 0.86, rib_ink)

        rgb = np.where(gmask[..., None], gcol, rgb)
        height = np.where(gmask, gh, height)
        ink = np.where(gmask, g_ink, ink)
        mask |= gmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.48, outer_ink_px=2.0, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.05)


def synth_prickly_pear(seed: int, size: int = 320) -> np.ndarray:
    """Synthesize asymmetric 3D-shaded prickly-pear cactus pads with woody base, glochids & small buds."""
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
        rgb = np.where(sh[..., None], rgb * 0.66, rgb)

        pedt = ndimage.distance_transform_edt(pmask).astype(np.float32)
        dome = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
        ph = base_h + 0.26 * dome
        nw_pad = np.clip((-(xx - px) - (yy - py)) / (rx * 1.5) * 0.5 + 0.5, 0.0, 1.0)
        if p_idx == 0:
            c_shd, c_sun = np.array([68.0, 64.0, 42.0]), np.array([124.0, 118.0, 76.0])
        else:
            c_shd, c_sun = np.array([42.0, 68.0, 34.0]), np.array([106.0, 142.0, 72.0])
        pt = np.clip(0.52 * nw_pad + 0.32 * dome + 0.24 * (warp - 0.45), 0.0, 1.0)[..., None]
        pcol = c_shd.astype(np.float32) + (c_sun.astype(np.float32) - c_shd.astype(np.float32)) * pt

        # Subtle warm-tan glochid spine tufts
        for _ in range(8):
            ax = px + rng.uniform(-0.60, 0.60) * rx
            ay = py + rng.uniform(-0.60, 0.60) * ry
            ad = np.hypot(xx - ax, yy - ay)
            sp = (ad < 1.45) & pmask & (pedt > 4.0)
            pcol = np.where(sp[..., None], pcol * 0.52 + np.array([168.0, 152.0, 108.0], dtype=np.float32) * 0.48, pcol)

        pink = np.clip(1.95 - pedt, 0.0, 1.0) * pmask * 0.84
        rgb = np.where(pmask[..., None], pcol, rgb)
        height = np.where(pmask, ph, height)
        ink = np.where(pmask, pink, ink)
        mask |= pmask

    # 2 small muted terracotta-rose rim buds (zero bullseye rings!)
    for px, py, ang, rx, _, _ in pads[-2:]:
        fx = px + math.cos(ang) * (rx * 0.76)
        fy = py + math.sin(ang) * (rx * 0.76)
        fd = np.hypot(xx - fx, yy - fy) + (warp - 0.5) * 1.8
        fmask = fd < 5.6
        nw_b = np.clip((-(xx - fx) - (yy - fy)) / 7.0 * 0.5 + 0.5, 0.0, 1.0)[..., None]
        fcol = np.array([148.0, 68.0, 44.0], dtype=np.float32) + nw_b * np.array([46.0, 44.0, 22.0])
        rgb = np.where(fmask[..., None], fcol, rgb)
        height = np.where(fmask, 0.88, height)
        ink = np.where((fd >= 4.3) & (fd < 5.9), 0.82, ink)
        mask |= fmask

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.44, outer_ink_px=1.9, seed=seed)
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
    """Synthesize fine-textured subarctic heather/lingonberry woody cushion mounds (zero 4-leaf stars!)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32), indexing="ij")
    cx, cy = size * 0.5, size * 0.5
    height = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    warp = warped_fbm(size, seed=seed + 61, min_freq=5, max_freq=56, warp_px=11.0)
    stipple_hi = periodic_fbm(size, min_freq=26, max_freq=136, beta=1.20, seed=seed + 79)
    stipple_mid = periodic_fbm(size, min_freq=12, max_freq=64, beta=1.40, seed=seed + 83)

    # Creeping dark dwarf-birch woody stems radiating irregularly under heath cushions
    for bi in range(9):
        ang = bi * (2.0 * math.pi / 9.0) + rng.uniform(-0.35, 0.35)
        ts = np.linspace(0.0, 1.0, 36)
        blen = rng.uniform(52.0, 92.0)
        bx = cx + np.cos(ang + 0.34 * np.sin(ts * 3.4 + bi)) * (ts * blen)
        by = cy + np.sin(ang + 0.34 * np.sin(ts * 3.4 + bi)) * (ts * blen)
        bw = 5.2 * (1.0 - ts * 0.78) + 1.2
        bdist = np.hypot(xx[..., None] - bx[None, None, ::2], yy[..., None] - by[None, None, ::2])
        bm = (bdist / bw[None, None, ::2]).min(axis=-1) < 1.0
        bedt = ndimage.distance_transform_edt(bm).astype(np.float32)
        rgb = np.where(bm[..., None], np.array([58.0, 42.0, 30.0], dtype=np.float32) * (0.80 + 0.35 * stipple_mid[..., None]), rgb)
        height = np.where(bm, 0.20, height)
        ink = np.where(bm, np.clip(1.3 - bedt, 0.0, 1.0) * 0.76, ink)
        mask |= bm

    # 8 overlapping rounded cushion hummocks with mottled burgundy, russet, olive & lichen micro-tufts
    mounds = [
        (cx - 34, cy - 14, 42.0, "russet"),
        (cx + 28, cy + 14, 40.0, "burgundy"),
        (cx - 8, cy + 28, 38.0, "olive"),
        (cx + 16, cy - 26, 34.0, "russet"),
        (cx - 44, cy + 18, 28.0, "olive"),
        (cx + 44, cy - 10, 27.0, "burgundy"),
        (cx - 2, cy - 4, 36.0, "burgundy"),
        (cx + 8, cy + 4, 30.0, "olive"),
    ]
    pal = {
        "burgundy": (np.array([48.0, 22.0, 20.0]), np.array([108.0, 48.0, 42.0]), np.array([152.0, 82.0, 68.0])),
        "russet": (np.array([54.0, 32.0, 20.0]), np.array([118.0, 70.0, 40.0]), np.array([162.0, 108.0, 58.0])),
        "olive": (np.array([34.0, 44.0, 22.0]), np.array([76.0, 90.0, 38.0]), np.array([122.0, 130.0, 58.0])),
    }
    for mi, (bx, by, br, pkey) in enumerate(mounds):
        cd, cm_col, cl = [c.astype(np.float32) for c in pal[pkey]]
        dx, dy = xx - bx, yy - by
        d = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        # Fine cushion edge ruffle (`14` & `23` micro-tuft bumps, NEVER 4-pointed maple lobes!)
        eff = br * (
            0.86
            + 0.06 * np.cos(ang * 13.0 + mi * 1.9)
            + 0.05 * np.cos(ang * 23.0 - mi * 1.1)
            + 0.18 * (warp - 0.5)
            + 0.09 * (stipple_hi - 0.5)
        )
        cm = d < eff
        sh = (np.hypot(dx - 4.5, dy - 5.5) < eff * 1.05) & mask & (~cm)
        rgb = np.where(sh[..., None], rgb * 0.68, rgb)

        cedt = ndimage.distance_transform_edt(cm).astype(np.float32)
        dome = np.sqrt(np.clip(1.0 - (d / np.maximum(eff, 1.0)) ** 2, 0.0, 1.0))
        nw_m = np.clip((-dx - dy) / (br * 1.5) * 0.5 + 0.5, 0.0, 1.0)
        tuft_mix = 0.58 * stipple_hi + 0.42 * stipple_mid
        ch = 0.30 + 0.38 * dome + 0.18 * tuft_mix
        tone = np.clip(0.38 * nw_m + 0.28 * dome + 0.42 * (tuft_mix - 0.35), 0.0, 1.0)[..., None]
        ccol = np.where(
            tone < 0.5,
            cd + (cm_col - cd) * (tone * 2.0),
            cm_col + (cl - cm_col) * ((tone - 0.5) * 2.0),
        )
        # Tiny pale heather blossom / lichen flecks on 35% of high stipple peaks
        fleck = (stipple_hi > 0.84) & (stipple_mid > 0.55) & (cedt > 3.0)
        ccol = np.where(fleck[..., None], ccol * 0.55 + np.array([186.0, 146.0, 148.0], dtype=np.float32) * 0.45, ccol)
        crev = np.clip((0.32 - tuft_mix) * 3.2, 0.0, 0.58)[..., None]
        ccol *= 1.0 - crev
        c_ink = np.maximum(np.clip(1.7 - cedt, 0.0, 1.0) * cm * 0.78, np.clip((0.20 - stipple_hi) * 3.6, 0.0, 0.48) * cm)
        rgb = np.where(cm[..., None], ccol, rgb)
        height = np.where(cm, ch, height)
        ink = np.where(cm, c_ink, ink)
        mask |= cm

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.44, outer_ink_px=1.9, seed=seed)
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
        warp = warped_fbm(size, seed=seed + 17, min_freq=3, max_freq=18, warp_px=16.0)
        cryst = periodic_fbm(size, min_freq=12, max_freq=72, beta=1.35, seed=seed + 41)
        dx = (xx - size * 0.5) / 98.0
        dy = (yy - size * 0.5) / 86.0
        ang = np.arctan2(dy, dx)
        d = np.hypot(dx, dy) / (0.88 + 0.10 * np.cos(ang * 5.0 + 0.5) + 0.24 * (warp - 0.5))
        mask = d < 1.0
        edt = ndimage.distance_transform_edt(mask).astype(np.float32)

        # Crisp glacial frost-heave fracture ridges (sunlit white crest paired with deep glacier-blue fissure)
        f1 = warped_fbm(size, seed=seed + 61, min_freq=3, max_freq=10, warp_px=20.0) - 0.5
        f2 = warped_fbm(size, seed=seed + 73, min_freq=4, max_freq=12, warp_px=16.0) - 0.48
        sh1 = np.exp(-0.5 * ((f1 - 0.016) / 0.018) ** 2)
        hi1 = np.exp(-0.5 * ((f1 + 0.016) / 0.018) ** 2)
        sh2 = np.exp(-0.5 * ((f2 - 0.015) / 0.017) ** 2) * 0.75
        hi2 = np.exp(-0.5 * ((f2 + 0.015) / 0.017) ** 2) * 0.75
        sh_t = np.clip(sh1 + sh2, 0.0, 1.0)[..., None]
        hi_t = np.clip(hi1 + hi2, 0.0, 1.0)[..., None]

        plate = np.array([186.0, 212.0, 236.0], dtype=np.float32) + (cryst[..., None] - 0.5) * 28.0
        rgb = plate * (1.0 - hi_t * 0.85) + np.array([244.0, 250.0, 255.0], dtype=np.float32) * (hi_t * 0.85)
        rgb = rgb * (1.0 - sh_t * 0.88) + np.array([86.0, 124.0, 166.0], dtype=np.float32) * (sh_t * 0.88)

        feather = np.sin(np.clip(edt / 22.0, 0.0, 1.0) * (math.pi * 0.5)) ** 1.3
        ice_a = feather * (0.50 + 0.28 * np.maximum(sh_t[..., 0], hi_t[..., 0]))
        rgba = np.concatenate([np.clip(rgb, 0, 255), np.clip(ice_a * 255.0, 0, 255)[..., None]], axis=-1).astype(np.uint8)
        return decontaminate_rgba(trim_and_fit_rgba(rgba, max_dim=size, pad_frac=0.05), alpha_cutoff=4)

    out = shade_height_painterly(height, mask, rgb, ink_creases=ink, bevel_strength=0.36, outer_ink_px=1.5, seed=seed)
    return trim_and_fit_rgba(out, max_dim=size, pad_frac=0.06)


# ---------------------------------------------------------------------------
# Seamless Painterly Ground Palette Builder (`512x512` RGBA8)
# ---------------------------------------------------------------------------


def build_seamless_palette_texture(
    kind: str,
    seed: int,
    base_tex_a: np.ndarray | None = None,
    base_tex_b: np.ndarray | None = None,
) -> Image.Image:
    """Build a rich, 100% wrap-seamless 512x512 RGBA8 ground texture with zero grid artifacts."""
    n = PALETTE_SIZE
    f_macro = warped_fbm(n, seed=seed + 1, min_freq=2, max_freq=9, warp_px=24.0)
    f_med = warped_fbm(n, seed=seed + 2, min_freq=5, max_freq=18, warp_px=14.0)
    f_fine = periodic_fbm(n, min_freq=10, max_freq=42, beta=1.65, seed=seed + 3)
    f_blade = periodic_fbm(n, min_freq=10, max_freq=48, beta=1.60, anisotropy=(2.1, 0.8), angle_rad=0.55, seed=seed + 4)

    # Extract normalized zero-mean periodic micro-detail from real warehouse base texture(s),
    # gently damping 1-3 px pixel grit while preserving 4-24 px painterly stone/grass brushwork!
    detail_rgb = np.zeros((n, n, 3), dtype=np.float32)
    if base_tex_a is not None:
        sa = make_toroidal_seamless(base_tex_a, flatten_sigma=28.0)
        sa_dev = np.clip(sa - sa.mean(axis=(0, 1), keepdims=True), -26.0, 26.0)
        if base_tex_b is not None:
            sb = make_toroidal_seamless(base_tex_b, flatten_sigma=28.0)
            sb_dev = np.clip(sb - sb.mean(axis=(0, 1), keepdims=True), -26.0, 26.0)
            mix = f_macro[..., None]
            detail_rgb = sa_dev * mix + sb_dev * (1.0 - mix)
        else:
            detail_rgb = sa_dev
        detail_soft = np.stack([ndimage.gaussian_filter(detail_rgb[..., c], sigma=1.15, mode="wrap") for c in range(3)], axis=-1)
        detail_rgb = 0.65 * detail_soft + 0.35 * detail_rgb

    # Color palettes & surface micro-relief tuned to match `media_1795821203623_e3cd2937.jpg`
    presets: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], float]] = {
        # (shadow_rgb, mid_rgb, highlight_rgb, detail_gain)
        "grass_lush": ((42, 68, 26), (74, 104, 40), (112, 138, 54), 0.84),
        "grass_clover": ((38, 64, 25), (68, 98, 38), (108, 136, 52), 0.82),
        "grass_meadow": ((48, 74, 30), (84, 110, 44), (122, 142, 60), 0.84),
        "grass_forest": ((42, 66, 28), (74, 100, 40), (110, 132, 53), 0.82),
        "grass_dry": ((84, 80, 40), (126, 116, 60), (164, 148, 80), 0.86),
        "grass_savanna": ((90, 76, 34), (134, 114, 50), (172, 146, 70), 0.88),
        "grass_cold": ((68, 74, 46), (106, 110, 70), (144, 142, 98), 0.84),
        "tundra": ((70, 68, 48), (108, 104, 76), (148, 144, 116), 0.86),
        "tundra_lichen": ((66, 70, 46), (104, 106, 72), (156, 158, 128), 0.86),
        "forest_floor": ((40, 34, 21), (72, 62, 36), (104, 92, 48), 0.84),
        "forest_floor_moss": ((32, 44, 21), (62, 76, 34), (98, 114, 46), 0.82),
        "forest_floor_pine": ((48, 35, 22), (82, 58, 34), (116, 86, 48), 0.82),
        # Dark murky bog-water & wet peat so standing marsh pools contrast against mossy forest_floor hummocks!
        "swamp": ((22, 36, 28), (39, 57, 43), (62, 86, 58), 0.22),
        "mud": ((32, 26, 20), (56, 45, 34), (84, 68, 50), 0.28),
        "dirt": ((72, 52, 34), (112, 84, 56), (148, 114, 78), 0.88),
        "dirt_dry": ((96, 74, 48), (138, 110, 74), (174, 142, 96), 0.86),
        "rock_gray": ((66, 68, 66), (104, 106, 102), (144, 144, 138), 0.90),
        "rock_slate": ((48, 52, 54), (84, 88, 90), (124, 128, 128), 0.90),
        "rock_brown": ((60, 48, 38), (96, 80, 62), (134, 114, 88), 0.88),
        "rock_sandstone": ((106, 60, 38), (156, 96, 60), (198, 134, 84), 0.88),
        "rock_mountain": ((76, 78, 80), (116, 118, 118), (154, 156, 152), 0.90),
        "rock_snow": ((156, 174, 198), (206, 220, 236), (244, 248, 254), 0.80),
        "snow": ((168, 188, 214), (218, 230, 244), (249, 251, 255), 0.76),
        "ice": ((106, 142, 164), (148, 180, 198), (196, 218, 232), 0.78),
        "sand_beach": ((112, 98, 72), (146, 128, 94), (178, 158, 120), 0.80),
        "beach_wet": ((90, 78, 58), (120, 104, 78), (150, 132, 102), 0.82),
        "sand_desert": ((154, 114, 76), (200, 158, 110), (232, 192, 142), 0.86),
        "sand_dunes": ((158, 118, 74), (206, 164, 110), (236, 198, 144), 0.86),
        "water_ocean": ((18, 48, 84), (32, 76, 118), (58, 110, 152), 0.76),
        "water_shallow": ((22, 74, 86), (42, 112, 118), (78, 148, 148), 0.78),
    }
    c0, c1, c2, gain = presets[kind]
    p0 = np.array(c0, dtype=np.float32)
    p1 = np.array(c1, dtype=np.float32)
    p2 = np.array(c2, dtype=np.float32)

    # Medium painterly gouache brushstrokes (`k = 4..18 cycles / 512px`) without 2-4px gravel/tin-foil grit!
    f_tactile = periodic_fbm(n, min_freq=8, max_freq=34, beta=1.55, seed=seed + 29)
    f_ripple = periodic_fbm(n, min_freq=6, max_freq=26, beta=1.60, anisotropy=(2.4, 0.78), angle_rad=0.42, seed=seed + 19)

    if "sand" in kind or "beach" in kind or kind in ("snow", "rock_snow"):
        t = np.clip(0.30 * f_macro + 0.42 * f_ripple + 0.28 * f_tactile, 0.0, 1.0)[..., None]
    elif "grass" in kind:
        t = np.clip(0.30 * f_macro + 0.28 * f_med + 0.42 * f_blade, 0.0, 1.0)[..., None]
    elif "rock" in kind:
        strata = periodic_fbm(n, min_freq=5, max_freq=48, beta=1.45, anisotropy=(2.2, 0.85), angle_rad=-0.45, seed=seed + 23)
        t = np.clip(0.28 * f_macro + 0.42 * strata + 0.30 * f_tactile, 0.0, 1.0)[..., None]
    elif kind == "water_ocean":
        wave_iso = periodic_fbm(n, min_freq=5, max_freq=28, beta=1.25, seed=seed + 37)
        t = np.clip(0.30 * f_macro + 0.44 * wave_iso + 0.26 * f_tactile, 0.0, 1.0)[..., None]
    elif kind in ("swamp", "mud", "water_shallow"):
        wave = periodic_fbm(n, min_freq=14, max_freq=64, beta=1.38, anisotropy=(2.6, 0.78), angle_rad=-0.36, seed=seed + 37)
        t = np.clip(0.32 * f_macro + 0.40 * wave + 0.28 * f_tactile, 0.0, 1.0)[..., None]
    else:
        t = np.clip(0.34 * f_macro + 0.34 * f_med + 0.32 * f_tactile, 0.0, 1.0)[..., None]

    rgb = np.where(t < 0.5, p0 + (p1 - p0) * (t * 2.0), p1 + (p2 - p1) * ((t - 0.5) * 2.0))
    rgb += detail_rgb * gain

    # Surface-specific painterly accents (strictly periodic!)
    if kind in ("forest_floor", "forest_floor_moss"):
        moss_p = np.clip((f_macro - 0.52) * 2.8, 0.0, 1.0)[..., None]
        moss_c = np.array([58.0, 82.0, 32.0], dtype=np.float32) + (f_blade[..., None] - 0.5) * 26.0
        rgb = rgb * (1.0 - 0.55 * moss_p) + moss_c * (0.55 * moss_p)
        leaf_fleck = (f_fine > 0.84) & (f_med > 0.45)
        rgb = np.where(leaf_fleck[..., None], rgb * 0.65 + np.array([128.0, 86.0, 44.0], dtype=np.float32) * 0.35, rgb)
    elif kind == "swamp":
        # Silky murky bog-water ripples + cohesive duckweed pads + deep peat pools (zero black speckle!)
        pool = np.clip((0.48 - f_macro) * 2.2, 0.0, 0.58)[..., None]
        rgb = rgb * (1.0 - pool) + np.array([18.0, 31.0, 25.0], dtype=np.float32) * pool
        duck = ndimage.gaussian_filter(np.clip((f_med - 0.62) * 3.0, 0.0, 0.68), sigma=1.1, mode="wrap")[..., None]
        rgb = rgb * (1.0 - duck) + np.array([62.0, 88.0, 50.0], dtype=np.float32) * duck
    elif kind == "mud":
        puddle = np.clip((0.44 - f_macro) * 2.2, 0.0, 0.52)[..., None]
        rgb = rgb * (1.0 - puddle) + np.array([26.0, 22.0, 17.0], dtype=np.float32) * puddle
        sheen = ndimage.gaussian_filter(np.clip((f_med - 0.65) * 2.8, 0.0, 0.48), sigma=1.0, mode="wrap")[..., None]
        rgb = rgb * (1.0 - sheen) + np.array([82.0, 70.0, 54.0], dtype=np.float32) * sheen
    elif kind in ("tundra", "tundra_lichen", "grass_cold"):
        lich = np.clip((f_med - 0.60) * 2.6, 0.0, 0.68)[..., None]
        rgb = rgb * (1.0 - lich) + np.array([154.0, 158.0, 128.0], dtype=np.float32) * lich
    elif "rock" in kind and kind != "rock_snow":
        fiss = np.abs(f_med - 0.5)
        crack = np.clip((0.024 - fiss) * 34.0, 0.0, 0.44)[..., None]
        rgb *= 1.0 - crack
    elif kind == "ice":
        fiss = np.abs(f_med - 0.5)
        frost_line = np.clip((0.020 - fiss) * 34.0, 0.0, 0.45)[..., None]
        rgb = rgb * (1.0 - frost_line) + np.array([228.0, 242.0, 250.0], dtype=np.float32) * frost_line

    # Smooth gouache NW brushstroke relief at 3-px and 6-px strides (zero 1-2px salt-and-pepper static!)
    bump = 0.48 * f_med + 0.34 * f_tactile + 0.18 * f_fine
    gx1 = np.roll(bump, -3, axis=1) - np.roll(bump, 3, axis=1)
    gy1 = np.roll(bump, -3, axis=0) - np.roll(bump, 3, axis=0)
    gx2 = np.roll(bump, -6, axis=1) - np.roll(bump, 6, axis=1)
    gy2 = np.roll(bump, -6, axis=0) - np.roll(bump, 6, axis=0)
    relief_scale = 11.0 if kind in ("swamp", "mud", "snow", "rock_snow") else 14.5
    rgb += (-0.52 * (gx1 + gy1) - 0.48 * (gx2 + gy2))[..., None] * relief_scale
    rgb += detail_rgb * (gain * 0.14)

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
        SpriteSpec("stones_dotw_tan_gt_lrk.png", "decal", 0.45, 0.85, True, False, ["desert", "savanna", "coast", "lush_meadow"], "existing", "nature/rocks/cluster/stones_dotw_tan_gt_lrk.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster"),
        SpriteSpec("random_stones03.png", "decal", 0.45, 0.85, True, False, ["alpine", "tundra", "coast", "desert"], "existing", "nature/rocks/cluster/random_stones03.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster"),

        # --- Tier 4: Canopies & Spreading Root Trunks (`canopy`, 2.5 - 5.5 tiles) ---
        SpriteSpec("canopy_gnarled_roots_a.png", "canopy", 3.2, 5.2, True, True, ["temperate_forest", "jungle", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_gnarled_root_trunk(seed=101, n_roots=10, size=512)),
        SpriteSpec("canopy_gnarled_roots_b.png", "canopy", 3.0, 4.8, True, True, ["temperate_forest", "jungle", "swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_gnarled_root_trunk(seed=205, n_roots=8, size=512)),
        SpriteSpec("canopy_temperate_billow_a.png", "canopy", 3.2, 5.4, True, True, ["temperate_forest", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=301, style="temperate_olive", size=512)),
        SpriteSpec("canopy_temperate_billow_b.png", "canopy", 3.0, 5.0, True, True, ["temperate_forest", "lush_meadow"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=309, style="temperate_emerald", size=512)),
        SpriteSpec("canopy_oak_crown_a.png", "canopy", 3.0, 5.2, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/temperate/trees/oak/oak_aa3.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Oak", max_dim=512, sat_scale=0.92, val_scale=0.95, gamma=1.06, warm_shift=(1.02, 1.0, 0.92), ink_strength=0.46),
        SpriteSpec("canopy_oak_crown_b.png", "canopy", 3.0, 5.0, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/temperate/trees/cluster/trees03.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Trees/Cluster", max_dim=512, sat_scale=1.08, val_scale=0.94, gamma=1.08, warm_shift=(0.98, 1.03, 0.90), ink_strength=0.48),
        SpriteSpec("canopy_broadleaf_crown_a.png", "canopy", 3.2, 5.4, True, True, ["temperate_forest", "jungle", "savanna"], "warehouse", "nature/plants/warm/trees/baobab/baobab.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees/Baobab", max_dim=512, sat_scale=1.02, val_scale=0.96, gamma=1.05, warm_shift=(1.0, 1.02, 0.92), ink_strength=0.46),
        SpriteSpec("canopy_jungle_emergent.png", "canopy", 3.4, 5.5, True, True, ["jungle"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=512, generator=lambda: synth_billowing_canopy(seed=407, style="jungle_emergent", size=512)),
        SpriteSpec("canopy_palm_fan_a.png", "canopy", 2.6, 4.4, True, True, ["jungle", "coast"], "warehouse", "nature/plants/warm/trees/palm/evermotion_plants001.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees/Palm", max_dim=448, sat_scale=0.94, val_scale=0.90, gamma=1.10, warm_shift=(0.94, 1.02, 0.88), ink_strength=0.48),
        SpriteSpec("canopy_palm_cluster_b.png", "canopy", 2.8, 4.8, True, True, ["jungle", "coast"], "warehouse", "nature/plants/warm/trees/palm/cocopalm_aa5.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Trees/Palm", max_dim=512, sat_scale=0.96, val_scale=0.98, gamma=1.02, warm_shift=(1.02, 1.0, 0.94), ink_strength=0.44),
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
        SpriteSpec("prop_boulder_sandstone_mesa_a.png", "prop", 1.8, 3.4, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=448, generator=lambda: synth_stepped_boulder(seed=833, style="sandstone", size=448, n_steps=5, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_sandstone_crag_b.png", "prop", 1.3, 2.3, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=352, generator=lambda: synth_stepped_boulder(seed=849, style="sandstone_crag", size=352, n_steps=4, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_snow_crag_a.png", "prop", 1.8, 3.2, True, True, ["alpine", "snowfield", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=448, generator=lambda: synth_stepped_boulder(seed=865, style="snow_crag", size=448, n_steps=5, base_grain_rgb=rock_grain)),
        SpriteSpec("prop_boulder_snow_cluster.png", "prop", 1.5, 2.6, True, True, ["alpine", "snowfield", "tundra"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=416, generator=lambda: synth_snow_boulder_cluster(seed=829, size=416, base_grain_rgb=rock_grain)),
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
        SpriteSpec("understory_jungle_broadleaf_a.png", "understory", 1.0, 1.9, True, True, ["jungle", "swamp"], "warehouse", "nature/plants/large_leafy_jungle_plant.png", "Maptool Objects, N Bushes plants stuff/Elephant ear 01", max_dim=300, sat_scale=1.04, val_scale=0.92, gamma=1.06, warm_shift=(0.96, 1.04, 0.88), ink_strength=0.46),
        SpriteSpec("understory_jungle_broadleaf_b.png", "understory", 1.0, 1.8, True, True, ["jungle"], "warehouse", "nature/plants/broadleaf_forest_plant.png", "Maptool Objects, N Bushes plants stuff/Elephant ear 01", max_dim=300, sat_scale=1.04, val_scale=0.94, gamma=1.05, warm_shift=(0.96, 1.04, 0.88), ink_strength=0.46),
        SpriteSpec("understory_shrub_woodland_a.png", "understory", 1.1, 2.0, True, True, ["temperate_forest", "lush_meadow"], "warehouse", "nature/plants/top_down_dense_bush_cluster.png", "Maptool Objects, N Trees/Baobab 01", max_dim=320, sat_scale=0.94, val_scale=0.94, gamma=1.06, warm_shift=(1.0, 1.0, 0.90), ink_strength=0.46),
        SpriteSpec("understory_shrub_woodland_b.png", "understory", 1.0, 1.9, True, True, ["temperate_forest", "lush_meadow", "taiga"], "warehouse", "nature/plants/temperate/brush/brush_nit1.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush", max_dim=320, sat_scale=0.98, val_scale=0.98, gamma=1.02, ink_strength=0.40),
        SpriteSpec("understory_shrub_woodland_c.png", "understory", 0.9, 1.7, True, True, ["temperate_forest", "lush_meadow", "jungle"], "warehouse", "nature/plants/bush4.png", "Maptool Objects, N Bushes plants stuff/bush4", max_dim=300, sat_scale=0.84, val_scale=0.88, gamma=1.12, warm_shift=(0.96, 1.0, 0.88), ink_strength=0.48),
        SpriteSpec("understory_shrub_berry_flower.png", "understory", 0.85, 1.5, True, True, ["lush_meadow", "temperate_forest"], "warehouse", "nature/plants/flowers/flowerpatch01_c.png", "Maptool Backgrounds, Enviroment/Plants/Flowers", max_dim=280, sat_scale=0.90, val_scale=0.94, gamma=1.05, ink_strength=0.42),
        SpriteSpec("understory_scrub_dry_a.png", "understory", 0.85, 1.6, True, True, ["savanna", "desert", "tundra"], "warehouse", "nature/plants/warm/brush/dried_grassclump_b.png", "Maptool Backgrounds, Enviroment/Plants/Warm/Brush", max_dim=280, sat_scale=0.92, val_scale=0.92, gamma=1.06, ink_strength=0.40),
        SpriteSpec("understory_tundra_heather.png", "understory", 0.85, 1.6, True, True, ["tundra", "alpine"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=300, generator=lambda: synth_tundra_heather(seed=941, size=300)),
        SpriteSpec("understory_desert_cactus_barrel.png", "understory", 0.85, 1.6, True, True, ["desert"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_desert_cactus_barrel(seed=953, size=320)),
        SpriteSpec("understory_desert_prickly_pear.png", "understory", 0.95, 1.8, True, True, ["desert", "savanna"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_prickly_pear(seed=967, size=320)),
        SpriteSpec("understory_agave_spiky.png", "understory", 0.85, 1.6, True, True, ["desert", "savanna", "coast"], "warehouse", "nature/plants/plant_14.png", "Maptool Objects, N Bushes plants stuff/Plant 14", max_dim=280, sat_scale=1.08, val_scale=0.88, gamma=1.10, warm_shift=(0.94, 1.04, 0.90), ink_strength=0.46),
        SpriteSpec("understory_cattail_sedge_a.png", "understory", 0.9, 1.7, True, True, ["swamp", "coast"], "warehouse", "nature/plants/water/plants/cattail_b.png", "Maptool Backgrounds, Enviroment/Plants/Water/Plants", max_dim=300, sat_scale=1.0, val_scale=0.98, gamma=1.02, ink_strength=0.38),
        SpriteSpec("understory_swamp_cattails_b.png", "understory", 1.0, 1.8, True, True, ["swamp"], "synthesized", "", "Procedural painterly synthesis (`tools/curate_terrain_assets.py`), CC0 1.0", max_dim=320, generator=lambda: synth_swamp_cattails(seed=977, size=320)),
        SpriteSpec("understory_dune_grass_a.png", "understory", 0.8, 1.5, True, False, ["coast", "savanna"], "warehouse", "nature/plants/temperate/brush/grasslong01_c.png", "Maptool Backgrounds, Enviroment/Plants/Temperate/Brush", max_dim=280, sat_scale=0.94, val_scale=0.92, gamma=1.06, warm_shift=(1.04, 1.0, 0.88), ink_strength=0.36),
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
        SpriteSpec("decal_pebbles_grey.png", "decal", 0.45, 0.85, True, False, ["alpine", "tundra", "coast", "temperate_forest"], "warehouse", "nature/rocks/cluster/stones_dotw_grey2_gt_lrk.png", "Maptool Backgrounds, Enviroment/Rocky/Cluster", max_dim=256, sat_scale=0.35, val_scale=0.95, gamma=1.04, warm_shift=(1.0, 1.02, 0.98), ink_strength=0.34),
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
    PaletteSpec("rock_snow", "rock_snow.png", "snow", 8, True, ["alpine", "snowfield", "tundra"], True, 2016, "textures/terrain/rock/gray/vuklek.png", "textures/terrain/snow/sno_007.jpg", "Composite from Maptool Textures (Natural/Rock/Gray, Natural/Snow) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("snow", "snow.png", "snow", 6, True, ["snowfield", "alpine", "taiga"], True, 2017, "textures/terrain/snow/windshield_7_am.jpg", "textures/terrain/snow/sno_007.jpg", "Composite from Maptool Textures (Natural/Snow) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("ice", "ice.png", None, 6, False, ["snowfield", "alpine", "tundra"], True, 2018, "textures/terrain/snow/windshield_7_am.jpg", "textures/terrain/rock/slate_rough.jpg", "Composite from Maptool Textures (Natural/Snow, Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_beach", "sand_beach.png", "beach", 4, True, ["coast"], True, 2019, "textures/terrain/sand/brown/sands.jpg", "textures/terrain/dirt/light/floor_soilandgravel3.jpg", "Composite from Maptool Textures (Natural/Sand/Brown, Natural/Dirt/Light) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_desert", "sand_desert.png", "desert_sand", 5, True, ["desert"], True, 2020, "textures/terrain/sand/brown/sands.jpg", "textures/terrain/sand/brown/sahara.jpg", "Composite from Maptool Textures (Natural/Sand/Brown) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("water_ocean", "water_ocean.png", "deep_water", 8, False, ["coast"], True, 2021, "textures/terrain/water/ocean/choppy_sea_blue_kpl_hrc.png", "textures/terrain/water/ocean/water1alg_dgw.png", "Composite from Maptool Textures (Natural/Water/Ocean) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("water_shallow", "water_shallow.png", "shallow_water", 6, False, ["coast", "swamp"], True, 2022, "textures/terrain/water/ocean/choppy_sea_green_kpl_hrc.png", "textures/terrain/water/ocean/choppy_sea_blue_kpl_hrc.png", "Composite from Maptool Textures (Natural/Water/Ocean) + periodic synthesis (`tools/curate_terrain_assets.py`)"),

    # 8 New High-Craft Seamless Biome Variants (keeps total <= MAX_PALETTE_ENTRIES = 32!)
    PaletteSpec("forest_floor_moss", "forest_floor_moss.png", "forest_floor", 5, True, ["temperate_forest", "jungle", "swamp"], False, 2023, "textures/terrain/grass/dark_green/jungle_floor.jpg", "textures/terrain/swamp/swamptilelg_sc_dgw.png", "Composite from Maptool Textures (Natural/Grass/Dark Green, Natural/Swamp) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("forest_floor_pine", "forest_floor_pine.png", "forest_floor", 4, True, ["taiga", "temperate_forest", "alpine"], False, 2024, "textures/terrain/dirt/dark/floor_soilandgravel7.jpg", "textures/terrain/dirt/light/floor_soilandgravel5.jpg", "Composite from Maptool Textures (Natural/Dirt) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("grass_clover", "grass_clover.png", "lush_grass", 5, True, ["lush_meadow", "temperate_forest"], False, 2025, "textures/terrain/grass/dark_green/floor_grass3andsoil.jpg", "textures/terrain/grass/dark_green/jungle_floor.jpg", "Composite from Maptool Textures (Natural/Grass/Dark Green) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("tundra_lichen", "tundra_lichen.png", "tundra", 5, True, ["tundra", "alpine"], False, 2026, "textures/terrain/snow/wintry_tundra.jpg", "textures/terrain/rock/slate_rough.jpg", "Composite from Maptool Textures (Wintry Tundra, Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_slate", "rock_slate.png", "rock", 6, True, ["temperate_forest", "alpine", "coast"], False, 2027, "textures/terrain/rock/slate_rough.jpg", "textures/terrain/rock/brown/wet_cavern_floor1_kpl_hrc.png", "Composite from Maptool Textures (Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("rock_sandstone", "rock_sandstone.png", "rock", 6, True, ["desert", "savanna"], False, 2028, "textures/terrain/rock/andesite_floor.png", "textures/terrain/rock/brown/wet_cavern_floor2_kpl_hrc.png", "Composite from Maptool Textures (Natural/Rock) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
    PaletteSpec("sand_dunes", "sand_dunes.png", "desert_sand", 6, True, ["desert"], False, 2029, "textures/terrain/sand/brown/sahara.jpg", "textures/terrain/sand/brown/sands.jpg", "Composite from Maptool Textures (Natural/Sand/Brown) + periodic synthesis (`tools/curate_terrain_assets.py`)"),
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
        # Re-grade bleached yellow-chartreuse fronds into lush deep tropical emerald/jade with crisp pinna ribs!
        yellow_t = np.clip((rgb[..., 0] - rgb[..., 1] * 0.62) / 95.0, 0.0, 1.0) * (alpha > 16.0)
        rgb[..., 0] *= 0.68 - 0.30 * yellow_t
        rgb[..., 1] *= 0.94 - 0.04 * yellow_t
        rgb[..., 2] = rgb[..., 2] * 0.80 + rgb[..., 1] * 0.14 * yellow_t
        # Crisp dual-scale unsharp mask on frond pinnae
        b1 = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=0.9) for c in range(3)], axis=-1)
        b2 = np.stack([ndimage.gaussian_filter(rgb[..., c], sigma=2.4) for c in range(3)], axis=-1)
        rgb = np.clip(rgb + (rgb - b1) * 0.68 + (rgb - b2) * 0.34, 0.0, 255.0)
        # Deep crown-heart AO + NW sunlight / SE shade gradient
        h, w = luma.shape
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
        rad = np.hypot(xx, yy)
        heart_ao = 1.0 - 0.42 * np.exp(-((rad / 0.24) ** 2))
        nw_sun = 0.86 + 0.26 * np.clip((-xx - yy) * 0.45 + 0.5, 0.0, 1.0)
        rgb *= (heart_ao * nw_sun)[..., None]
        arr[..., :3] = np.clip(rgb, 0.0, 255.0)
        arr[..., 3] = np.clip((alpha - 28.0) / 0.88, 0.0, 255.0)
        return decontaminate_rgba(arr.astype(np.uint8), alpha_cutoff=14)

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


def polish_palette_brushstrokes_in_place() -> None:
    """Keep k=4..16 painterly gouache brushstrokes while damping k>=20 2-4px gravel/tin-foil static by ~48%."""
    n = PALETTE_SIZE
    ky = np.fft.fftfreq(n) * n
    kx = np.fft.rfftfreq(n) * n
    gx, gy = np.meshgrid(kx, ky)
    k = np.hypot(gx, gy)
    log_k = np.log2(np.maximum(k, 1.0))
    # Gentle boost on k=4..15 medium gouache brush dabs; smooth ~50% roll-off on k>=20 high-freq pixel static!
    gouache_bell = np.exp(-0.5 * ((log_k - math.log2(9.0)) / 0.85) ** 2).astype(np.float32)
    gouache_bell[0, 0] = 0.0
    t_hi = np.clip((k - 17.0) / (34.0 - 17.0), 0.0, 1.0).astype(np.float32)
    smooth_hi = t_hi * t_hi * (3.0 - 2.0 * t_hi)

    for pspec in PALETTE_SPECS:
        dst = PALETTE_DIR / pspec.filename
        if not dst.exists():
            continue
        arr = np.asarray(Image.open(dst).convert("RGBA"), dtype=np.float32)
        rgb = arr[..., :3].copy()

        if pspec.id in ("swamp", "mud") and float((rgb <= 1.0).mean()) > 0.02:
            fresh = build_seamless_palette_texture(pspec.id, seed=pspec.seed)
            arr = np.asarray(fresh, dtype=np.float32)
            rgb = arr[..., :3].copy()

        if pspec.id == "forest_floor_pine":
            mean_p = rgb.mean(axis=(0, 1), keepdims=True)
            target_mean = np.array([68.0, 54.0, 33.0], dtype=np.float32)[None, None, :]
            rgb = (rgb - mean_p) * 0.96 + target_mean
        elif pspec.id == "sand_beach":
            mean_p = rgb.mean(axis=(0, 1), keepdims=True)
            if float(mean_p[0, 0, 0]) > 158.0:
                target_mean = np.array([146.0, 128.0, 94.0], dtype=np.float32)[None, None, :]
                rgb = (rgb - mean_p) * 1.02 + target_mean
        elif pspec.id == "beach_wet":
            mean_p = rgb.mean(axis=(0, 1), keepdims=True)
            if float(mean_p[0, 0, 0]) > 132.0:
                target_mean = np.array([120.0, 104.0, 78.0], dtype=np.float32)[None, None, :]
                rgb = (rgb - mean_p) * 1.04 + target_mean
        elif pspec.id == "water_ocean":
            # Strictly 360-degree radially isotropic ocean swells & wavelets (`beta=1.12` across k=4..28)
            # so tiled overview zoom (`planet_coast`) has Sobel >= 0.039 AND zero directional FFT lattice spikes!
            fresh_w = build_seamless_palette_texture("water_ocean", seed=pspec.seed)
            rgb = np.asarray(fresh_w, dtype=np.float32)[..., :3].copy()
            iso_swell = periodic_fbm(n, min_freq=4, max_freq=28, beta=1.10, seed=pspec.seed + 733)
            iso_n = (iso_swell - float(iso_swell.mean())) / float(iso_swell.std() + 1e-6)
            sgx = np.roll(iso_n, -4, axis=1) - np.roll(iso_n, 4, axis=1)
            sgy = np.roll(iso_n, -4, axis=0) - np.roll(iso_n, 4, axis=0)
            s_bev = ((-sgx - sgy) - float((-sgx - sgy).mean())) / float(np.std(-sgx - sgy) + 1e-6)
            ocean_crest = np.array([0.84, 1.05, 1.12], dtype=np.float32)
            rgb = rgb + (iso_n * 21.0 + s_bev * 7.5)[..., None] * ocean_crest
            target_w = np.array([46.0, 85.0, 125.0], dtype=np.float32)[None, None, :]
            rgb = rgb - rgb.mean(axis=(0, 1), keepdims=True) + target_w

        # Idempotent Goldilocks g2 calibration: keeps k=4..16 gouache brushstrokes intact while setting 2-texel
        # micro-gradient (`k >= 17`) into the reference battlemap sweet spot (`0.165..0.195`, zero gravel static!)
        luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
        dx_l = np.roll(luma, -2, axis=1) - np.roll(luma, 2, axis=1)
        dy_l = np.roll(luma, -2, axis=0) - np.roll(luma, 2, axis=0)
        cur_grad = float(np.sqrt(np.mean(dx_l * dx_l + dy_l * dy_l)))

        if pspec.id in ("swamp", "mud") and cur_grad < 0.130:
            # Build silky bog/mud water with std-normalized gouache ripple relief (`g2 ~ 0.155`, zero black clipping!)
            fresh = build_seamless_palette_texture(pspec.id, seed=pspec.seed)
            rgb = np.asarray(fresh, dtype=np.float32)[..., :3].copy()
            b_stroke = 0.50 * warped_fbm(n, seed=pspec.seed + 711, min_freq=6, max_freq=20, warp_px=10.0) + 0.50 * periodic_fbm(
                n, min_freq=10, max_freq=30, beta=1.30, seed=pspec.seed + 719
            )
            bgx = np.roll(b_stroke, -2, axis=1) - np.roll(b_stroke, 2, axis=1)
            bgy = np.roll(b_stroke, -2, axis=0) - np.roll(b_stroke, 2, axis=0)
            b_bev = ((-bgx - bgy) - float((-bgx - bgy).mean())) / float(np.std(-bgx - bgy) + 1e-6)
            bog_tint = np.array([0.85, 1.06, 0.92], dtype=np.float32) if pspec.id == "swamp" else np.array([1.06, 0.98, 0.86], dtype=np.float32)
            rgb = np.clip(rgb + b_bev[..., None] * 14.5 * bog_tint, 4.0, 250.0)
            luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
            dx_l = np.roll(luma, -2, axis=1) - np.roll(luma, 2, axis=1)
            dy_l = np.roll(luma, -2, axis=0) - np.roll(luma, 2, axis=0)
            cur_grad = float(np.sqrt(np.mean(dx_l * dx_l + dy_l * dy_l)))

        if pspec.id != "water_ocean":
            target_g2 = (
                0.125
                if pspec.id in ("snow", "rock_snow")
                else (
                    0.165
                    if pspec.id in ("swamp", "mud")
                    else (0.178 if pspec.id in ("sand_beach", "beach_wet", "water_shallow", "dirt", "dirt_dry") else 0.196)
                )
            )
            if abs(cur_grad - target_g2) > 0.018:
                mean_rgb = rgb.mean(axis=(0, 1), keepdims=True)
                ratio_hi = float(np.clip(target_g2 / max(cur_grad, 0.04), 0.45, 1.85))
                filt = (1.0 + 0.08 * gouache_bell) * ((1.0 - smooth_hi) + ratio_hi * smooth_hi)
                for c in range(3):
                    sp_c = np.fft.rfft2(rgb[..., c] - mean_rgb[0, 0, c])
                    rgb[..., c] = mean_rgb[0, 0, c] + np.fft.irfft2(sp_c * filt, s=(n, n)).astype(np.float32)

        # Tame neon pixel saturation outliers (`sat_p90` <= ~0.76 on lush grass & foliage ground!)
        if "grass" in pspec.id or "forest_floor" in pspec.id:
            rgb_c = np.clip(rgb, 0.0, 255.0)
            cmax = rgb_c.max(axis=-1, keepdims=True)
            cmin = rgb_c.min(axis=-1, keepdims=True)
            sat = (cmax - cmin) / np.maximum(cmax, 1.0)
            excess = np.clip(sat - 0.62, 0.0, 1.0)
            target_sat = np.where(sat > 0.62, 0.62 + excess * 0.32, sat)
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

    print(f"[1/4] Building & cleaning {len(sprite_specs)} battlemap clutter sprites...", flush=True)
    sprite_manifest: list[dict] = []
    for spec in sprite_specs:
        dst = CLUTTER_DIR / spec.filename
        reuse_this = args.reuse_built or (args.synth_only and spec.source_kind != "synthesized")
        if reuse_this and dst.exists():
            with Image.open(dst) as im:
                w, h = im.size
        elif spec.source_kind == "existing":
            # Clean alpha/zero-alpha RGB bleed in-place while preserving exact pixel dimensions!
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

    if not (args.reuse_built or args.synth_only):
        polish_decal_borders_in_place()

    print(f"[2/4] Building {len(PALETTE_SPECS)} seamless 512x512 RGBA8 ground palette textures...", flush=True)
    for pspec in PALETTE_SPECS:
        dst = PALETTE_DIR / pspec.filename
        if (args.reuse_built or args.synth_only) and dst.exists():
            continue
        ta = resolver.try_load_rgb(pspec.tex_a_rel)
        tb = resolver.try_load_rgb(pspec.tex_b_rel)
        if ta is None and dst.exists():
            ta = np.asarray(Image.open(dst).convert("RGB"), dtype=np.uint8)
        im = build_seamless_palette_texture(pspec.id, seed=pspec.seed, base_tex_a=ta, base_tex_b=tb)
        assert im.size == (PALETTE_SIZE, PALETTE_SIZE) and im.mode == "RGBA"
        im.save(dst)

    if args.polish_assets or not (args.reuse_built or args.synth_only):
        print("[2.5/4] Polishing periodic palette brushstrokes across all 30 ground textures...", flush=True)
        polish_palette_brushstrokes_in_place()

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
    p_build.add_argument("--polish-assets", action="store_true", help="Feather rectangular warehouse decals and boost periodic palette brushstrokes")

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
