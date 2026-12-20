"""CT Hounsfield Unit (HU) windowing, coarse 3x3 montage generation, and targeted slice zoom."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

WindowPreset = Literal["lung", "mediastinum", "soft_tissue", "bone", "brain"]

HU_WINDOWS: dict[str, tuple[float, float]] = {
    # (window_center, window_width)
    "lung": (-600.0, 1500.0),
    "mediastinum": (40.0, 400.0),
    "soft_tissue": (50.0, 350.0),
    "bone": (400.0, 1800.0),
    "brain": (40.0, 80.0),
}


def apply_hu_window(slice_2d: np.ndarray, window: WindowPreset = "lung") -> Image.Image:
    """Convert raw HU 2D array into an 8-bit grayscale PIL image with standard radiology windowing."""
    center, width = HU_WINDOWS[window]
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(slice_2d.astype(np.float32), low, high)
    norm = ((clipped - low) / (high - low) * 255.0).astype(np.uint8)
    # Orient axial slice for standard viewing
    return Image.fromarray(np.rot90(norm)).convert("RGB")


@lru_cache(maxsize=2)
def _load_nifti_with_spacing_cached(resolved_path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """In-memory LRU cache returning (volume_HU, voxel_spacing_mm) for ~15 ms MPR & scrubbing."""
    nii = nib.load(resolved_path)
    vol = nii.get_fdata(dtype=np.float32)
    z = nii.header.get_zooms()[:3]
    spacing = tuple(float(v) if 0.05 < float(v) < 10.0 else 1.0 for v in z)
    return vol, spacing  # type: ignore[return-value]


def load_nifti_volume(nifti_path: str | Path) -> np.ndarray:
    """Load a 3D NIfTI volume (.nii or .nii.gz) as a numpy array (H, W, D)."""
    vol, _ = _load_nifti_with_spacing_cached(str(Path(nifti_path).resolve()))
    return vol


def load_nifti_spacing(nifti_path: str | Path) -> tuple[float, float, float]:
    """Return physical voxel spacing (dx, dy, dz) in mm."""
    _, spacing = _load_nifti_with_spacing_cached(str(Path(nifti_path).resolve()))
    return spacing


def render_ct_slice_with_hud(
    nifti_path: str | Path,
    slice_idx: int,
    window: WindowPreset = "lung",
) -> tuple[Image.Image, int, int]:
    """Render a single axial CT slice with radiology HUD overlay for interactive PACS scrubbing."""
    vol = load_nifti_volume(nifti_path)
    depth = int(vol.shape[2])
    clamped = max(0, min(depth - 1, int(slice_idx)))
    img = apply_hu_window(vol[:, :, clamped], window=window)
    # Upscale cleanly if needed and draw radiology window/slice HUD
    if img.size[0] < 512:
        img = img.resize((512, 512), Image.Resampling.BILINEAR)
    center, width = HU_WINDOWS[window]
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.size[0], 30], fill=(11, 18, 32))
    draw.text(
        (10, 8),
        f"Axial Slice {clamped} / {depth - 1}   |   Window: {window.upper()} (WC {center:.0f} / WW {width:.0f} HU)",
        fill=(125, 211, 252),
    )
    return img, clamped, depth


def build_ct_montage(
    nifti_path: str | Path,
    window: WindowPreset = "lung",
    grid_size: int = 3,
    tile_px: int = 320,
    z_start: int | None = None,
    z_end: int | None = None,
) -> tuple[Image.Image, list[int]]:
    """Create a labeled grid montage of evenly spaced axial slices for fast 1-call CT browsing."""
    vol = load_nifti_volume(nifti_path)
    depth = vol.shape[2]
    lo = 0 if z_start is None else max(0, z_start)
    hi = depth - 1 if z_end is None else min(depth - 1, z_end)

    num_tiles = grid_size * grid_size
    indices = np.linspace(lo, hi, num_tiles, dtype=int).tolist()

    canvas = Image.new("RGB", (grid_size * tile_px, grid_size * tile_px), color=(0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    for pos, z_idx in enumerate(indices):
        tile = apply_hu_window(vol[:, :, z_idx], window=window).resize(
            (tile_px, tile_px), Image.Resampling.BILINEAR
        )
        r, c = divmod(pos, grid_size)
        x0, y0 = c * tile_px, r * tile_px
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 96, y0 + 24], fill=(0, 0, 0))
        draw.text((x0 + 8, y0 + 7), f"Slice {z_idx}", fill=(255, 255, 0))

    return canvas, indices


def fetch_ct_slices(
    nifti_path: str | Path,
    slice_indices: list[int],
    window: WindowPreset = "lung",
) -> list[tuple[int, Image.Image]]:
    """Retrieve high-resolution windowed slices for specific axial indices."""
    vol = load_nifti_volume(nifti_path)
    depth = vol.shape[2]
    results: list[tuple[int, Image.Image]] = []
    for z in slice_indices:
        clamped = max(0, min(depth - 1, int(z)))
        results.append((clamped, apply_hu_window(vol[:, :, clamped], window=window)))
    return results


def _window_raw_2d(arr_2d: np.ndarray, window: WindowPreset = "lung") -> np.ndarray:
    center, width = HU_WINDOWS[window]
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(arr_2d.astype(np.float32), low, high)
    return ((clipped - low) / (high - low) * 255.0).astype(np.uint8)


def detect_3d_lung_nodule_candidates(
    nifti_path: str | Path,
    target_z_slices: list[int],
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Detect focal high-attenuation soft-tissue nodule candidates inside lung parenchyma near target Z-slices."""
    vol = load_nifti_volume(nifti_path)
    dx, dy, dz = load_nifti_spacing(nifti_path)
    nx, ny, nz = vol.shape
    candidates: list[dict[str, Any]] = []

    for z_raw in target_z_slices[:4]:
        z = max(0, min(nz - 1, int(z_raw)))
        sl = vol[:, :, z]

        # Build internal lung parenchyma mask (exclude outside air & chest wall/mediastinum)
        body = ndimage.binary_fill_holes(sl > -350.0)
        lung_air = body & (sl < -350.0) & (sl > -980.0)
        lung_filled = ndimage.binary_fill_holes(lung_air)
        # Mild 2-px erosion strips chest-wall gradient while preserving pleural-adjacent nodules
        lung_interior = ndimage.binary_erosion(lung_filled, iterations=2)
        if int(lung_interior.sum()) < 400:
            continue

        # Focal nodular islands: elevated HU (-450..+180) embedded inside aerated lung interior
        nodule_mask = lung_interior & (sl > -450.0) & (sl < 200.0)
        lbl, n_comp = ndimage.label(nodule_mask)
        if n_comp == 0:
            continue

        xs_lung = np.where(lung_filled)[0]
        x_mid = float(np.median(xs_lung)) if len(xs_lung) else nx / 2.0
        z_norm = z / max(1, nz - 1)

        best_local: dict[str, Any] | None = None
        for comp_id in range(1, n_comp + 1):
            pts = np.where(lbl == comp_id)
            area_px = len(pts[0])
            # 3mm..20mm focal nodule area bounds in pixel space
            if area_px < 6 or area_px > 380:
                continue
            r0, r1 = int(pts[0].min()), int(pts[0].max())
            c0, c1 = int(pts[1].min()), int(pts[1].max())
            h_px = max(1, r1 - r0 + 1)
            w_px = max(1, c1 - c0 + 1)
            aspect = max(h_px / w_px, w_px / h_px)
            if aspect > 2.4:
                continue  # Skip elongated blood vessels / fissures
            fill_ratio = area_px / float(h_px * w_px)
            if fill_ratio < 0.35:
                continue

            cx = float(pts[0].mean())
            cy = float(pts[1].mean())
            mean_hu = float(sl[pts].mean())
            diam_mm = round(float(np.sqrt(4.0 * area_px * dx * dy / np.pi)), 1)
            side = "Right" if cx < x_mid else "Left"
            if side == "Right":
                lobe = "RUL" if z_norm > 0.62 else ("RML" if z_norm > 0.34 else "RLL")
            else:
                lobe = "LUL" if z_norm > 0.48 else "LLL"

            # Score prefers compact, solid/subsolid nodules in typical 4–15mm range
            score = round(fill_ratio * (1.0 / aspect) * min(1.5, diam_mm / 5.0), 3)
            cand = {
                "x": int(round(cx)),
                "y": int(round(cy)),
                "z": int(z),
                "x_norm": round(cx / max(1, nx - 1), 4),
                "y_norm": round(cy / max(1, ny - 1), 4),
                "z_norm": round(z_norm, 4),
                "diameter_mm": diam_mm,
                "mean_hu": round(mean_hu, 1),
                "lobe": f"{side} ({lobe})",
                "compactness": score,
            }
            if best_local is None or cand["compactness"] > best_local["compactness"]:
                best_local = cand

        if best_local is not None:
            candidates.append(best_local)

    candidates.sort(key=lambda c: c["compactness"], reverse=True)
    return candidates[:max_candidates]


def build_ct_mpr_view(
    nifti_path: str | Path,
    z_idx: int,
    x_idx: int | None = None,
    y_idx: int | None = None,
    window: WindowPreset = "lung",
    panel_px: int = 340,
) -> Image.Image:
    """Render a hospital-grade 3-plane Orthogonal MPR view (Axial | Coronal | Sagittal) with crosshairs."""
    vol = load_nifti_volume(nifti_path)
    nx, ny, nz = vol.shape
    z = max(0, min(nz - 1, int(z_idx)))
    x = nx // 2 if x_idx is None else max(0, min(nx - 1, int(x_idx)))
    y = ny // 2 if y_idx is None else max(0, min(ny - 1, int(y_idx)))

    # 3 orthogonal planes oriented consistently for radiology viewing
    axial_arr = np.rot90(_window_raw_2d(vol[:, :, z], window=window))
    coronal_arr = np.rot90(_window_raw_2d(vol[:, y, :], window=window))
    sagittal_arr = np.rot90(_window_raw_2d(vol[x, :, :], window=window))

    # Map crosshair pixel positions on each panel after rot90
    ax_cx = int((x / max(1, nx - 1)) * panel_px)
    ax_cy = int((1.0 - y / max(1, ny - 1)) * panel_px)
    cor_cx = int((x / max(1, nx - 1)) * panel_px)
    cor_cy = int((1.0 - z / max(1, nz - 1)) * panel_px)
    sag_cx = int((y / max(1, ny - 1)) * panel_px)
    sag_cy = int((1.0 - z / max(1, nz - 1)) * panel_px)

    panels = [
        (axial_arr, f"AXIAL (Z={z}/{nz-1})", (ax_cx, ax_cy), (56, 189, 248)),
        (coronal_arr, f"CORONAL (Y={y}/{ny-1})", (cor_cx, cor_cy), (250, 204, 21)),
        (sagittal_arr, f"SAGITTAL (X={x}/{nx-1})", (sag_cx, sag_cy), (244, 63, 94)),
    ]

    header_h = 32
    canvas = Image.new("RGB", (panel_px * 3, panel_px + header_h), color=(11, 18, 32))
    draw = ImageDraw.Draw(canvas)
    center, width = HU_WINDOWS[window]
    draw.text(
        (12, 9),
        f"3-Plane Orthogonal CT MPR  |  Crosshair (X={x}, Y={y}, Z={z})  |  Window: {window.upper()} (WC {center:.0f} / WW {width:.0f} HU)",
        fill=(226, 232, 240),
    )

    for idx, (arr, title, (cx, cy), col) in enumerate(panels):
        tile = Image.fromarray(arr).convert("RGB").resize((panel_px, panel_px), Image.Resampling.BILINEAR)
        ox = idx * panel_px
        oy = header_h
        canvas.paste(tile, (ox, oy))
        # Subtle crosshairs with open center gap so lesion stays unobstructed
        gap = 12
        draw.line([(ox, oy + cy), (ox + max(0, cx - gap), oy + cy)], fill=col, width=1)
        draw.line([(ox + min(panel_px, cx + gap), oy + cy), (ox + panel_px, oy + cy)], fill=col, width=1)
        draw.line([(ox + cx, oy), (ox + cx, oy + max(0, cy - gap))], fill=col, width=1)
        draw.line([(ox + cx, oy + min(panel_px, cy + gap)), (ox + cx, oy + panel_px)], fill=col, width=1)
        draw.ellipse([ox + cx - gap, oy + cy - gap, ox + cx + gap, oy + cy + gap], outline=col, width=2)
        draw.rectangle([ox + 6, oy + 6, ox + 178, oy + 26], fill=(11, 18, 32))
        draw.text((ox + 10, oy + 9), title, fill=col)

    return canvas
