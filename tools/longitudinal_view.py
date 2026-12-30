"""Side-by-Side Longitudinal (Prior vs. Current) Comparison & Regional Change Heatmap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from agent.state import CaseManifest, StudyItem


def find_longitudinal_pair(case_dir: Path, manifest: CaseManifest) -> tuple[StudyItem, StudyItem] | None:
    """Return (prior_study, current_study) for cases with >=2 dated primary scans of the same modality."""
    # Exclude unrelated historical PACS distractors
    primaries = [
        s
        for s in manifest.studies
        if "historical" not in s.description.lower()
        and (case_dir / s.file_path).exists()
        and not s.file_path.lower().endswith((".nii", ".nii.gz"))
    ]
    if len(primaries) < 2:
        return None

    # Group by modality + approximate view (frontal/PA together so we don't diff PA vs Lateral!)
    def _view_bucket(s: StudyItem) -> str:
        v = (s.view_or_phase or "").lower()
        if "lat" in v:
            return "lateral"
        if any(k in v for k in ("front", "pa", "ap")):
            return "frontal"
        return "primary"

    buckets: dict[tuple[str, str], list[StudyItem]] = {}
    for s in primaries:
        buckets.setdefault((s.modality, _view_bucket(s)), []).append(s)

    best_pair: tuple[StudyItem, StudyItem] | None = None
    for _, items in buckets.items():
        dated = [x for x in items if x.exam_date]
        dated.sort(key=lambda x: x.exam_date)
        unique_dates = {x.exam_date for x in dated}
        if len(unique_dates) >= 2:
            best_pair = (dated[0], dated[-1])
            break

    return best_pair


def _hot_colormap(norm: np.ndarray) -> np.ndarray:
    """Map [0, 1] float array to a crisp radiology hot/amber-red RGB colormap."""
    x = np.clip(norm, 0.0, 1.0)
    r = np.clip(x * 2.5, 0.0, 1.0)
    g = np.clip((x - 0.35) * 2.2, 0.0, 1.0)
    b = np.clip((x - 0.72) * 3.5, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def build_longitudinal_comparison(
    case_dir: Path,
    manifest: CaseManifest,
    lang: str = "en",
) -> tuple[Image.Image | None, str]:
    """Generate a 3-panel Prior | Current | Change Heatmap comparison image + markdown metrics."""
    pair = find_longitudinal_pair(case_dir, manifest)
    if pair is None:
        return None, ""

    prior_s, curr_s = pair
    p_path = case_dir / prior_s.file_path
    c_path = case_dir / curr_s.file_path
    try:
        im_prior = Image.open(p_path).convert("RGB")
        im_curr = Image.open(c_path).convert("RGB")
    except Exception:
        return None, ""

    # Standardize panel resolution cleanly while preserving aspect ratio via center pad
    panel_w, panel_h = 340, 340
    p_fit = ImageOps.pad(im_prior, (panel_w, panel_h), color=(10, 14, 22), method=Image.Resampling.LANCZOS)
    c_fit = ImageOps.pad(im_curr, (panel_w, panel_h), color=(10, 14, 22), method=Image.Resampling.LANCZOS)

    # Normalize luminance inside the eroded shared anatomical ROI so letterbox/framing borders never trigger fake hotspots
    p_gray = np.asarray(p_fit.convert("L").filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.float32) / 255.0
    c_gray = np.asarray(c_fit.convert("L").filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.float32) / 255.0

    raw_fg = ((p_gray > 0.08) & (c_gray > 0.08)).astype(np.uint8) * 255
    eroded_fg = (
        np.asarray(Image.fromarray(raw_fg).filter(ImageFilter.MinFilter(size=25)), dtype=np.float32) / 255.0
    )
    # Soft elliptical anatomical ROI mask (suppresses outer neck/edge framing jitter)
    yy, xx = np.ogrid[:panel_h, :panel_w]
    cy, cx = panel_h * 0.5, panel_w * 0.5
    ry, rx = panel_h * 0.42, panel_w * 0.42
    ellip = np.clip(1.0 - (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 - 0.72) / 0.35, 0.0, 1.0).astype(np.float32)
    roi_weight = eroded_fg * ellip
    fg = roi_weight > 0.35

    if fg.sum() > 200:
        p_norm = (p_gray - p_gray[fg].mean()) / (p_gray[fg].std() + 1e-5)
        c_norm = (c_gray - c_gray[fg].mean()) / (c_gray[fg].std() + 1e-5)
        diff = np.abs(c_norm - p_norm) * roi_weight
    else:
        diff = np.abs(c_gray - p_gray) * ellip

    # Scale diff robustly to [0, 1] and suppress tiny sub-threshold registration jitter
    scale = max(float(np.percentile(diff[fg], 98.5)) if fg.sum() > 200 else float(diff.max()), 0.5)
    diff_norm = np.clip((diff / scale - 0.30) / 0.70, 0.0, 1.0) * roi_weight
    mean_delta = float(diff[fg].mean()) if fg.sum() > 200 else float(diff.mean())
    hot_area_pct = float((diff_norm > 0.35).sum()) / max(float(fg.sum()), 1.0) * 100.0

    # Blend hot change overlay onto current exam for instant anatomical localization
    heat_rgb = _hot_colormap(diff_norm)
    base_rgb = np.asarray(c_fit, dtype=np.float32)
    alpha = (diff_norm[..., None] * 0.68).astype(np.float32)
    overlay_rgb = np.clip(base_rgb * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    im_diff = Image.fromarray(overlay_rgb)

    # Compose crisp 3-panel clinical comparison canvas
    pad = 12
    header_h = 38
    canvas_w = panel_w * 3 + pad * 4
    canvas_h = header_h + panel_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (12, 18, 30))
    draw = ImageDraw.Draw(canvas)

    titles = [
        f"PRIOR: {prior_s.study_id} ({prior_s.exam_date})",
        f"CURRENT: {curr_s.study_id} ({curr_s.exam_date})",
        f"DELTA HEATMAP (Hot Area: {hot_area_pct:.1f}%)",
    ]
    colors = [(148, 163, 184), (56, 189, 248), (251, 146, 60)]
    panels = [p_fit, c_fit, im_diff]

    for i, (panel, title, col) in enumerate(zip(panels, titles, colors)):
        x0 = pad + i * (panel_w + pad)
        y0 = header_h + pad // 2
        draw.rectangle([x0, 6, x0 + panel_w, header_h - 2], fill=(22, 32, 50), outline=col, width=1)
        draw.text((x0 + 10, 14), title[:42], fill=col)
        canvas.paste(panel, (x0, y0))
        draw.rectangle([x0, y0, x0 + panel_w - 1, y0 + panel_h - 1], outline=(51, 65, 85), width=1)

    zh = lang == "zh"
    if zh:
        md = (
            f"**時序前後對比 (Longitudinal Diff):** `{prior_s.study_id}` ({prior_s.exam_date}) → "
            f"`{curr_s.study_id}` ({curr_s.exam_date}) · "
            f"**歸一化變化指標 (Δ):** `{mean_delta:.2f}σ` · **高變化區域佔比:** `{hot_area_pct:.1f}%`"
        )
    else:
        md = (
            f"**Longitudinal Interval Pair:** `{prior_s.study_id}` ({prior_s.exam_date}) → "
            f"`{curr_s.study_id}` ({curr_s.exam_date}) · "
            f"**Normalized Intensity Δ:** `{mean_delta:.2f}σ` · **High-Change Region:** `{hot_area_pct:.1f}%`"
        )
    return canvas, md
