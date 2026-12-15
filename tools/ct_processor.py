"""CT Hounsfield Unit (HU) windowing, coarse 3x3 montage generation, and targeted slice zoom."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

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
def _load_nifti_cached(resolved_path: str) -> np.ndarray:
    """In-memory LRU cache so interactive 2D CT slice scrubbing renders in ~15 ms."""
    nii = nib.load(resolved_path)
    return nii.get_fdata(dtype=np.float32)


def load_nifti_volume(nifti_path: str | Path) -> np.ndarray:
    """Load a 3D NIfTI volume (.nii or .nii.gz) as a numpy array (H, W, D)."""
    return _load_nifti_cached(str(Path(nifti_path).resolve()))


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
