"""Realistic interactive rotatable 3D body, organ & lesion viewer for MedCase-Agent (Track 9).

Key anatomical upgrades:
1. Physical millimeter proportions from NIfTI header voxel spacing (no squashed/stretched chests).
2. Skin-free real patient 3D lungs, heart, and continuous spine/ribcage from CT Hounsfield Units.
3. Real MRI-segmented human anatomical 3D meshes from BodyParts3D (DBCLS / Univ. of Tokyo, CC BY-SA 2.1 JP)
   for Knee Joint (Femur, Tibia, Fibula, Patella), Lumbar Spine (L1-L5, Sacrum, Intervertebral Discs),
   Brain & Neuroanatomy (Cortical Gyri, Cerebellum, Brainstem, Ventricles, Deep Nuclei), and
   Abdomen & Vascular (Liver, Spleen, Pancreas, Kidneys, Adrenals, Aorta, Splenic Vessels).
4. Dynamic organ/lobe/vertebra highlighting + non-clipped millimeter-scaled 3D lesion callout pins.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from scipy import ndimage
from skimage import measure

from agent.state import CaseManifest

MESH_CACHE_VERSION = "v3_clean"
ANATOMY_3D_DIR = Path(__file__).resolve().parent.parent / "assets" / "anatomy_3d"


@lru_cache(maxsize=8)
def _load_anatomy_atlas(atlas_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Load real MRI-segmented BodyParts3D anatomical meshes (in real physical mm)."""
    path = ANATOMY_3D_DIR / f"{atlas_name}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in data.files:
        if key.endswith("_v"):
            name = key[:-2]
            v = data[key].astype(np.float32)
            f = data[f"{name}_f"].astype(np.int32)
            if len(v) > 0 and len(f) > 0:
                parts[name] = (v, f)
    return parts or None


def _add_part_mesh(
    fig: go.Figure,
    verts: np.ndarray,
    faces: np.ndarray,
    name: str,
    color: str,
    opacity: float,
    hover_text: str,
    visible: bool | str = True,
    specular: float = 0.42,
    vertexcolor: list[str] | None = None,
) -> None:
    """Render a real anatomical triangle mesh with front-lit studio medical shading."""
    kwargs: dict[str, Any] = dict(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        name=name,
        opacity=opacity,
        hoverinfo="text" if hover_text else "skip",
        text=hover_text if hover_text else None,
        flatshading=False,
        lighting=dict(ambient=0.48, diffuse=0.88, specular=specular, roughness=0.38, fresnel=0.22),
        lightposition=dict(x=160, y=-320, z=220),
        showlegend=True,
        visible=visible,
    )
    if vertexcolor is not None:
        kwargs["vertexcolor"] = vertexcolor
    else:
        kwargs["color"] = color
    fig.add_trace(go.Mesh3d(**kwargs))


# ---------------------------------------------------------------------------
# Smooth Parametric Primitives (for Head/Brain/Abdomen/Spine + Lesion Pins)
# ---------------------------------------------------------------------------
def _ellipsoid_mesh(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    u_steps: int = 28,
    v_steps: int = 18,
    tilt_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, u_steps, endpoint=False)
    v = np.linspace(0, np.pi, v_steps)
    uu, vv = np.meshgrid(u, v)

    rx, ry, rz = radii
    x = rx * np.cos(uu) * np.sin(vv)
    y = ry * np.sin(uu) * np.sin(vv)
    z = rz * np.cos(vv)

    if tilt_deg != 0.0:
        rad = np.deg2rad(tilt_deg)
        c, s = np.cos(rad), np.sin(rad)
        x, z = x * c - z * s, x * s + z * c

    cx, cy, cz = center
    x = (x + cx).ravel()
    y = (y + cy).ravel()
    z = (z + cz).ravel()

    ii, jj, kk = [], [], []
    for r in range(v_steps - 1):
        for col in range(u_steps):
            cn = (col + 1) % u_steps
            p0 = r * u_steps + col
            p1 = r * u_steps + cn
            p2 = (r + 1) * u_steps + col
            p3 = (r + 1) * u_steps + cn
            ii.extend([p0, p1])
            jj.extend([p2, p2])
            kk.extend([p1, p3])
    return x, y, z, np.array(ii), np.array(jj), np.array(kk)


def _cylinder_mesh(
    p_bot: tuple[float, float, float],
    p_top: tuple[float, float, float],
    radius: float,
    steps: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p0 = np.array(p_bot, dtype=float)
    p1 = np.array(p_top, dtype=float)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return _ellipsoid_mesh(p_bot, (radius, radius, radius), 12, 8)
    axis_u = axis / length
    ref = np.array([0.0, 1.0, 0.0]) if abs(axis_u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = np.cross(axis_u, ref)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(axis_u, n1)

    angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    xs, ys, zs = [], [], []
    for pt in (p0, p1):
        for a in angles:
            v = pt + radius * (np.cos(a) * n1 + np.sin(a) * n2)
            xs.append(v[0])
            ys.append(v[1])
            zs.append(v[2])

    ii, jj, kk = [], [], []
    for c in range(steps):
        cn = (c + 1) % steps
        ii.extend([c, cn])
        jj.extend([steps + c, steps + c])
        kk.extend([cn, steps + cn])
    return np.array(xs), np.array(ys), np.array(zs), np.array(ii), np.array(jj), np.array(kk)


def _add_mesh(
    fig: go.Figure,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    k: np.ndarray,
    name: str,
    color: str,
    opacity: float,
    hover_text: str,
    visible: bool | str = True,
    specular: float = 0.35,
    vertexcolor: list[str] | None = None,
) -> None:
    kwargs: dict[str, Any] = dict(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        name=name,
        opacity=opacity,
        hoverinfo="text" if hover_text else "skip",
        text=hover_text if hover_text else None,
        flatshading=False,
        lighting=dict(ambient=0.55, diffuse=0.82, specular=specular, roughness=0.45),
        showlegend=True,
        visible=visible,
    )
    if vertexcolor is not None:
        kwargs["vertexcolor"] = vertexcolor
    else:
        kwargs["color"] = color
    fig.add_trace(go.Mesh3d(**kwargs))


def _add_lesion_pin(
    fig: go.Figure,
    pos: tuple[float, float, float],
    label: str,
    detail: str,
    color: str = "#ff3b5c",
    radius: float = 12.0,
    anchor_offset: tuple[float, float, float] | None = None,
    textposition: str = "middle right",
) -> None:
    """Add a glowing 3D lesion sphere + leader line + clinical callout pointing directly to the problem."""
    x, y, z, i, j, k = _ellipsoid_mesh(pos, (radius, radius, radius), u_steps=20, v_steps=14)
    clean_leg = label.replace("<br>", " ")
    _add_mesh(
        fig,
        x,
        y,
        z,
        i,
        j,
        k,
        name=f"Problem: {clean_leg[:30]}",
        color=color,
        opacity=0.95,
        hover_text=f"<b>{clean_leg}</b><br>{detail}",
        specular=0.6,
    )

    # Outer translucent pulse sphere so lesion stands out clearly inside semi-transparent organs
    ox, oy, oz, oi, oj, ok = _ellipsoid_mesh(pos, (radius * 1.65, radius * 1.65, radius * 1.65), u_steps=16, v_steps=12)
    fig.add_trace(
        go.Mesh3d(
            x=ox,
            y=oy,
            z=oz,
            i=oi,
            j=oj,
            k=ok,
            color=color,
            opacity=0.22,
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Crisp 3D pointer line extending outward to an unobstructed callout label
    off = anchor_offset or (radius * 2.8, -radius * 2.8, radius * 2.0)
    tip = (pos[0] + off[0], pos[1] + off[1], pos[2] + off[2])
    fig.add_trace(
        go.Scatter3d(
            x=[pos[0], tip[0]],
            y=[pos[1], tip[1]],
            z=[pos[2], tip[2]],
            mode="lines",
            line=dict(color="#fde047", width=4),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    prefix = "  " if "right" in textposition else ("  " if "left" in textposition else "")
    fig.add_trace(
        go.Scatter3d(
            x=[tip[0]],
            y=[tip[1]],
            z=[tip[2]],
            mode="markers+text",
            marker=dict(size=6, color="#fde047", line=dict(color="#0b1220", width=1)),
            text=[f"{prefix}{label}"],
            textposition=textposition,
            textfont=dict(color="#fef08a", size=12, family="Arial Black"),
            hoverinfo="text",
            hovertext=f"<b>{clean_leg}</b><br>{detail}",
            showlegend=False,
        )
    )


def _apply_medical_layout(
    fig: go.Figure,
    title: str,
    subtitle: str,
    camera_eye: dict[str, float] | None = None,
) -> go.Figure:
    axis_cfg = dict(
        showbackground=False,
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        title="",
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:#94a3b8'>{subtitle}</span>",
            x=0.02,
            y=0.97,
            font=dict(color="#f8fafc", size=15),
        ),
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        margin=dict(l=0, r=0, t=58, b=0),
        height=520,
        legend=dict(
            bgcolor="rgba(15,23,42,0.82)",
            bordercolor="rgba(148,163,184,0.28)",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=11),
            x=0.01,
            y=0.02,
        ),
        scene=dict(
            xaxis=axis_cfg,
            yaxis=axis_cfg,
            zaxis=axis_cfg,
            aspectmode="data",
            bgcolor="#0b1220",
            camera=dict(eye=camera_eye or dict(x=0.18, y=-2.15, z=0.22)),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# High-Res Real CT Anatomy Extraction (Body Shell + Lungs + Heart + Clean Skeleton)
# ---------------------------------------------------------------------------
def _keep_large_components(mask: np.ndarray, min_voxels: int = 300, max_keep: int | None = None) -> np.ndarray:
    lbl, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lbl, range(1, n + 1))
    order = np.argsort(-sizes)
    keep_ids = [int(idx) + 1 for idx in order if sizes[idx] >= min_voxels]
    if max_keep is not None:
        keep_ids = keep_ids[:max_keep]
    if not keep_ids:
        keep_ids = [int(order[0]) + 1]
    return np.isin(lbl, keep_ids)


def _extract_ct_anatomy_cached(nifti_path: Path) -> dict[str, Any]:
    """Extract physically scaled 3D Body Shell, Lungs, Heart, and solid clean Skeleton from real CT .nii.gz."""
    cache_path = nifti_path.parent / f".cache_3d_{MESH_CACHE_VERSION}_{nifti_path.stem}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    nii = nib.load(str(nifti_path))
    vol = nii.get_fdata(dtype=np.float32)
    orig_shape = np.array(vol.shape, dtype=np.int32)
    zooms = np.array(nii.header.get_zooms()[:3], dtype=np.float32)
    zooms = np.where((zooms > 0.05) & (zooms < 10.0), zooms, 1.0)

    # Balanced crisp isotropic grid (~4mm): keeps ribs 100% continuous while staying 60fps in WebGL
    target_xy = 96
    target_z = min(92, max(68, vol.shape[2] // 5))
    zf = (target_xy / vol.shape[0], target_xy / vol.shape[1], target_z / vol.shape[2])
    small = ndimage.zoom(vol, zf, order=1)
    spacing_mm = (zooms[0] / zf[0], zooms[1] / zf[1], zooms[2] / zf[2])

    # 1. Real Human Torso Body Shell (exclude CT table by opening + keeping single largest body component)
    raw_body = small > -320.0
    raw_body = ndimage.binary_opening(raw_body, iterations=2)
    body_solid = _keep_large_components(raw_body, min_voxels=1000, max_keep=1)
    for z in range(body_solid.shape[2]):
        body_solid[:, :, z] = ndimage.binary_fill_holes(body_solid[:, :, z])
    body_inner = ndimage.binary_erosion(body_solid, iterations=1)

    smooth_body = ndimage.gaussian_filter(body_solid.astype(np.float32), sigma=1.5)
    body_verts, body_faces, _, _ = measure.marching_cubes(
        smooth_body, level=0.48, spacing=spacing_mm, step_size=2
    )

    # 2. Real Patient 3D Lungs + Trachea (-980 to -310 HU inside thoracic cavity)
    raw_lung = body_inner & (small < -310.0) & (small > -980.0)
    raw_lung = ndimage.binary_opening(raw_lung, iterations=1)
    lung_mask = _keep_large_components(raw_lung, min_voxels=500, max_keep=2)
    lung_mask = ndimage.binary_closing(lung_mask, iterations=1)
    smooth_lung = ndimage.gaussian_filter(lung_mask.astype(np.float32), sigma=0.8)
    lung_verts, lung_faces, _, _ = measure.marching_cubes(
        smooth_lung, level=0.44, spacing=spacing_mm, step_size=1
    )

    # 3. Real 3D Heart & Anterior Mediastinum using a smooth anatomical ellipsoid mask (no flat box cuts!)
    lz_coords = np.where(lung_mask)
    heart_verts = np.zeros((0, 3), dtype=np.float32)
    heart_faces = np.zeros((0, 3), dtype=np.int32)
    if len(lz_coords[0]) > 100:
        lx0, lx1 = float(lz_coords[0].min()), float(lz_coords[0].max())
        ly0, ly1 = float(lz_coords[1].min()), float(lz_coords[1].max())
        lz0, lz1 = float(lz_coords[2].min()), float(lz_coords[2].max())
        # Smooth anatomical ellipsoid centered in left-anterior cardiac notch above diaphragm
        h_cx = lx0 + 0.55 * (lx1 - lx0)
        h_cy = ly0 + 0.40 * (ly1 - ly0)
        h_cz = lz0 + 0.36 * (lz1 - lz0)
        h_rx = max(4.0, 0.23 * (lx1 - lx0))
        h_ry = max(4.0, 0.28 * (ly1 - ly0))
        h_rz = max(4.0, 0.24 * (lz1 - lz0))
        gx, gy, gz = np.ogrid[: small.shape[0], : small.shape[1], : small.shape[2]]
        ellip_mask = ((gx - h_cx) / h_rx) ** 2 + ((gy - h_cy) / h_ry) ** 2 + ((gz - h_cz) / h_rz) ** 2 <= 1.0
        heart_raw = ellip_mask & body_inner & (~lung_mask) & (small > 5.0) & (small < 150.0)
        heart_clean = _keep_large_components(heart_raw, min_voxels=150, max_keep=1)
        if int(heart_clean.sum()) > 120:
            smooth_heart = ndimage.gaussian_filter(heart_clean.astype(np.float32), sigma=1.4)
            if float(smooth_heart.max()) > 0.45:
                heart_verts, heart_faces, _, _ = measure.marching_cubes(
                    smooth_heart, level=0.45, spacing=spacing_mm, step_size=1
                )

    # 4. Solid, Continuous Real Spine & Ribcage (ZERO floating confetti!)
    bone_raw = body_inner & (small > 160.0)
    bone_closed = ndimage.binary_closing(bone_raw, iterations=1)
    bone_clean = _keep_large_components(bone_closed, min_voxels=300, max_keep=3)
    smooth_bone = ndimage.gaussian_filter(bone_clean.astype(np.float32), sigma=0.7)
    if float(smooth_bone.max()) > 0.43:
        bone_verts, bone_faces, _, _ = measure.marching_cubes(
            smooth_bone, level=0.43, spacing=spacing_mm, step_size=1
        )
    else:
        bone_verts = np.zeros((0, 3), dtype=np.float32)
        bone_faces = np.zeros((0, 3), dtype=np.int32)

    # Center all meshes cleanly around the body centroid in physical millimeters
    center_mm = body_verts.mean(axis=0).astype(np.float32) if len(body_verts) > 0 else np.zeros(3, dtype=np.float32)
    if len(body_verts) > 0:
        body_verts = body_verts - center_mm
    if len(lung_verts) > 0:
        lung_verts = lung_verts - center_mm
    if len(heart_verts) > 0:
        heart_verts = heart_verts - center_mm
    if len(bone_verts) > 0:
        bone_verts = bone_verts - center_mm

    out = {
        "orig_shape": orig_shape,
        "small_shape": np.array(small.shape, dtype=np.int32),
        "spacing_mm": np.array(spacing_mm, dtype=np.float32),
        "center_mm": center_mm,
        "body_verts": body_verts.astype(np.float32),
        "body_faces": body_faces.astype(np.int32),
        "lung_verts": lung_verts.astype(np.float32),
        "lung_faces": lung_faces.astype(np.int32),
        "heart_verts": heart_verts.astype(np.float32),
        "heart_faces": heart_faces.astype(np.int32),
        "bone_verts": bone_verts.astype(np.float32),
        "bone_faces": bone_faces.astype(np.int32),
    }
    np.savez_compressed(cache_path, **out)
    return out


def _get_reference_thorax_meshes() -> dict[str, Any] | None:
    """Reuse a real high-res human torso/lungs/heart/skeleton template for realistic 2D CXR 3D mapping."""
    cases_root = Path(__file__).resolve().parent.parent / "data" / "cases"
    for candidate in ("ct3d_001", "ct3d_002", "ct3d_003"):
        nii_path = cases_root / candidate / "chest_ct.nii.gz"
        cache_path = nii_path.parent / f".cache_3d_{MESH_CACHE_VERSION}_{nii_path.stem}.npz"
        if nii_path.exists() or cache_path.exists():
            return _extract_ct_anatomy_cached(nii_path)
    return None


def _has_positive_mention(text: str, keywords: tuple[str, ...]) -> bool:
    """Return True only if a keyword appears in text WITHOUT clinical negation (e.g. 'no pleural effusion')."""
    neg_prefix = r"(?:no|without|absence of|absent|negative for|no evidence of|no sign of|no signs of|ruled out|rules out|free of|clear of)\s+(?:significant\s+|acute\s+|definite\s+|obvious\s+|focal\s+|bilateral\s+|pleural\s+|pulmonary\s+|pericardial\s+)?"
    # Split into short clauses so negation doesn't bleed across sentences
    clauses = re.split(r"[.;\n]+", text.lower())
    for clause in clauses:
        for kw in keywords:
            for m in re.finditer(re.escape(kw), clause):
                before = clause[max(0, m.start() - 48) : m.start()]
                if not re.search(neg_prefix + r"(?:\w+\s+){0,3}$", before):
                    return True
    return False


def _extract_diagnosis_context(final_state: dict[str, Any] | None) -> dict[str, Any]:
    if not final_state:
        return {"ran": False, "dx": "", "full_text": "", "ct_slices": [], "nodules_3d": [], "cxr_probs": {}, "citations": ""}

    cs = final_state.get("case_state") or {}
    report = cs.get("final_report") or {}
    dx = str(report.get("primary_diagnosis") or "")
    findings = [c.get("statement", "") for c in (report.get("findings") or [])]
    impression = [c.get("statement", "") for c in (report.get("impression") or [])]
    cites = sorted(
        {
            eid
            for c in (report.get("findings") or []) + (report.get("impression") or [])
            for eid in (c.get("evidence_ids") or [])
        }
    )

    ct_slices: list[int] = []
    nodules_3d: list[dict[str, Any]] = []
    cxr_probs: dict[str, float] = {}
    for so in final_state.get("specialist_outputs") or []:
        if so.get("tool") == "BiomedCLIP":
            for r in so.get("results") or []:
                if "slice_index" in r:
                    ct_slices.append(int(r["slice_index"]))
        elif so.get("tool") == "Nodule3D_HU":
            for r in so.get("results") or []:
                if "x_norm" in r and "y_norm" in r and "z_norm" in r:
                    nodules_3d.append(r)
        elif so.get("tool") == "TorchXRayVision":
            for r in so.get("results") or []:
                cxr_probs[str(r["pathology"])] = float(r["probability"])

    return {
        "ran": True,
        "dx": dx,
        "findings": findings,
        "impression": impression,
        "full_text": " ".join([dx] + findings + impression).lower(),
        "ct_slices": ct_slices,
        "nodules_3d": nodules_3d,
        "cxr_probs": cxr_probs,
        "citations": " ".join(f"[{c}]" for c in cites[:4]),
    }


def _color_real_lungs_by_region(
    lung_verts: np.ndarray,
    highlight_regions: set[str],
) -> list[str]:
    """Color individual anatomical lung lobes (RUL/RML/RLL/LUL/LLL) directly on the real 3D lung mesh."""
    if not highlight_regions:
        return ["#38bdf8"] * len(lung_verts)

    x_mid = float(np.median(lung_verts[:, 0]))
    z_min, z_max = float(lung_verts[:, 2].min()), float(lung_verts[:, 2].max())
    z_span = max(1.0, z_max - z_min)

    colors: list[str] = []
    for vx, _, vz in lung_verts:
        z_norm = (float(vz) - z_min) / z_span
        is_right = float(vx) < x_mid  # Anterior view: patient's right is -X
        if is_right:
            lobe = "RUL" if z_norm > 0.62 else ("RML" if z_norm > 0.34 else "RLL")
        else:
            lobe = "LUL" if z_norm > 0.48 else "LLL"

        if lobe in highlight_regions or "ALL" in highlight_regions:
            colors.append("#f97316")
        else:
            colors.append("#38bdf8")
    return colors


# ---------------------------------------------------------------------------
# Mode 1: Real Patient 3D CT Reconstruction (.nii.gz)
# ---------------------------------------------------------------------------
def build_3d_ct_figure(
    nifti_path: Path,
    manifest: CaseManifest,
    final_state: dict[str, Any] | None = None,
) -> go.Figure:
    meshes = _extract_ct_anatomy_cached(nifti_path)
    orig_z = int(meshes["orig_shape"][2])
    small_z = int(meshes["small_shape"][2])
    sz_mm = float(meshes["spacing_mm"][2])
    cz_mm = float(meshes["center_mm"][2])

    bv, bf = meshes["body_verts"], meshes["body_faces"]
    lv, lf = meshes["lung_verts"], meshes["lung_faces"]
    hv, hf = meshes["heart_verts"], meshes["heart_faces"]
    sv, sf = meshes["bone_verts"], meshes["bone_faces"]

    ctx = _extract_diagnosis_context(final_state)
    fig = go.Figure()

    # 1. Real Patient 3D Lungs (color-highlight affected lobe if diagnosed!)
    if len(lv) > 0:
        txt = ctx["full_text"]
        hot_lobes: set[str] = set()
        if ctx["ran"] and not any(k in ctx["dx"].lower() for k in ("normal", "no acute", "no significant")):
            if "right upper" in txt:
                hot_lobes.add("RUL")
            elif "right middle" in txt:
                hot_lobes.add("RML")
            elif "right lower" in txt:
                hot_lobes.add("RLL")
            elif "left upper" in txt:
                hot_lobes.add("LUL")
            elif "left lower" in txt:
                hot_lobes.add("LLL")

        vcols = _color_real_lungs_by_region(lv, hot_lobes) if hot_lobes else None
        _add_mesh(
            fig, lv[:, 0], lv[:, 1], lv[:, 2], lf[:, 0], lf[:, 1], lf[:, 2],
            name="Real Patient 3D Lungs",
            color="#38bdf8",
            opacity=0.34,
            hover_text=f"Real 3D Patient Lungs ({orig_z} axial CT slices)",
            vertexcolor=vcols,
        )

    # 3. Real 3D Heart & Mediastinum
    if len(hv) > 0:
        med_hot = ctx["ran"] and ("mediastin" in ctx["full_text"] or "cardiomegaly" in ctx["full_text"])
        _add_mesh(
            fig, hv[:, 0], hv[:, 1], hv[:, 2], hf[:, 0], hf[:, 1], hf[:, 2],
            name="Heart & Mediastinum",
            color="#f43f5e" if med_hot else "#fb7185",
            opacity=0.58 if med_hot else 0.42,
            hover_text="Real Patient Heart & Mediastinum",
        )

    # 4. Solid Continuous Real Spine & Ribcage (Zero floating confetti; toggleable in legend!)
    if len(sv) > 0:
        _add_mesh(
            fig, sv[:, 0], sv[:, 1], sv[:, 2], sf[:, 0], sf[:, 1], sf[:, 2],
            name="Spine & Ribcage (Click Legend to Toggle)",
            color="#e2e8f0",
            opacity=0.22,
            hover_text="Real Patient Spine & Ribcage (Bone HU)",
            specular=0.45,
        )

    # 5. BiomedCLIP Zoomed Slice Planes + Glowing 3D Lesion Pins
    if len(lv) > 0:
        x_min, x_max = float(lv[:, 0].min()), float(lv[:, 0].max())
        y_min, y_max = float(lv[:, 1].min()), float(lv[:, 1].max())
        z_min, z_max = float(lv[:, 2].min()), float(lv[:, 2].max())
        x_mid, y_mid = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    else:
        x_min, x_max, y_min, y_max, z_min, z_max = -100, 100, -80, 80, -100, 100
        x_mid, y_mid = 0.0, 0.0

    ct_slices = ctx["ct_slices"]
    for rank_idx, orig_slice in enumerate(ct_slices[:3], start=1):
        z_mm = (orig_slice * (small_z / max(1, orig_z))) * sz_mm - cz_mm
        fig.add_trace(
            go.Mesh3d(
                x=[x_min, x_max, x_max, x_min],
                y=[y_min, y_min, y_max, y_max],
                z=[z_mm, z_mm, z_mm, z_mm],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                name=f"Zoomed Slice {orig_slice} (BiomedCLIP #{rank_idx})",
                color="#f59e0b" if rank_idx == 1 else "#a855f7",
                opacity=0.16 if rank_idx == 1 else 0.08,
                hoverinfo="text",
                text=f"Agent-inspected CT Slice {orig_slice}/{orig_z} (BiomedCLIP #{rank_idx})",
                showlegend=True,
            )
        )

    if ctx["ran"]:
        txt = ctx["full_text"]
        dx_label = ctx["dx"] or "Pulmonary Abnormality"
        is_normal = any(k in dx_label.lower() for k in ("normal", "no acute", "no significant")) and "nodule" not in txt
        nodules_3d = ctx.get("nodules_3d") or []
        small_x, small_y, _ = [int(v) for v in meshes["small_shape"]]
        sx_mm, sy_mm, _ = [float(v) for v in meshes["spacing_mm"]]
        cx_mm, cy_mm, _ = [float(v) for v in meshes["center_mm"]]

        if not is_normal and nodules_3d:
            # Pin directly to REAL detected 3D HU (X, Y, Z) focal pulmonary nodule coordinates!
            for n_idx, cand in enumerate(nodules_3d[:2]):
                px = (float(cand["x_norm"]) * small_x) * sx_mm - cx_mm
                py = (float(cand["y_norm"]) * small_y) * sy_mm - cy_mm
                pz = (float(cand["z_norm"]) * small_z) * sz_mm - cz_mm
                off_x = -65.0 if px < x_mid else 60.0
                pin_lbl = (
                    f"{dx_label[:28]} (~{cand['diameter_mm']}mm, {cand['lobe']})"
                    if n_idx == 0
                    else f"Secondary Focus (~{cand['diameter_mm']}mm, {cand['lobe']})"
                )
                pin_detail = (
                    f"Real 3D HU Nodule Candidate at (X={cand['x']}, Y={cand['y']}, Z={cand['z']}) · "
                    f"Mean HU={cand['mean_hu']} · Evidence {ctx['citations'] or '[CT]'}"
                )
                _add_lesion_pin(
                    fig,
                    pos=(px, py, pz),
                    label=pin_lbl,
                    detail=pin_detail,
                    color="#ff3b5c" if n_idx == 0 else "#fb923c",
                    radius=max(8.5, min(14.0, float(cand["diameter_mm"]) * 1.4)),
                    anchor_offset=(off_x, -45.0, 26.0 + n_idx * 14.0),
                )
        elif not is_normal:
            if "left" in txt and "right" not in txt:
                px = x_min + 0.74 * (x_max - x_min)
                off_x = 55.0
            elif "right" in txt and "left" not in txt:
                px = x_min + 0.26 * (x_max - x_min)
                off_x = -65.0
            else:
                px = x_min + 0.28 * (x_max - x_min)
                off_x = -65.0

            py = y_mid
            if ct_slices:
                pz = (ct_slices[0] * (small_z / max(1, orig_z))) * sz_mm - cz_mm
                slice_note = f"Localized near Slice {ct_slices[0]}/{orig_z}"
            elif "upper" in txt:
                pz = z_min + 0.72 * (z_max - z_min)
                slice_note = "Upper lung lobe"
            elif "lower" in txt:
                pz = z_min + 0.28 * (z_max - z_min)
                slice_note = "Lower lung lobe"
            else:
                pz = z_min + 0.54 * (z_max - z_min)
                slice_note = "Mid-lung zone"

            _add_lesion_pin(
                fig,
                pos=(px, py, pz),
                label=dx_label[:40],
                detail=f"{slice_note} · Evidence {ctx['citations'] or '[CT]'}",
                color="#ff3b5c",
                radius=11.0,
                anchor_offset=(off_x, -45.0, 26.0),
            )
            if "mediastin" in txt:
                _add_lesion_pin(
                    fig,
                    pos=(x_mid, y_mid - 10.0, z_min + 0.58 * (z_max - z_min)),
                    label="Mediastinal Region",
                    detail=f"Mediastinal involvement noted · {ctx['citations']}",
                    color="#fb923c",
                    radius=10.0,
                    anchor_offset=(55.0, -55.0, 32.0),
                )
        subtitle = f"Real Patient 3D CT Body, Lungs, Heart & Skeleton ({orig_z} slices) · Diagnosis: {dx_label}"
    else:
        subtitle = f"Real Patient 3D CT Body, Lungs, Heart & Skeleton ({orig_z} slices) · Run Agent to pinpoint lesions"

    return _apply_medical_layout(fig, f"3D Real CT Anatomy — {manifest.case_id}", subtitle)


# ---------------------------------------------------------------------------
# Mode 2: Realistic 3D Human Thorax for 2D CXR (Uses Real CT-Derived Anatomy!)
# ---------------------------------------------------------------------------
def _build_3d_thorax_real_anatomy(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    """Render realistic 3D Human Torso + Real 3D Lungs + Real 3D Heart + Skeleton for 2D CXR cases."""
    meshes = _get_reference_thorax_meshes()
    if meshes is None:
        return _apply_medical_layout(go.Figure(), f"3D Thorax — {manifest.case_id}", "Reference CT mesh unavailable")

    bv, bf = meshes["body_verts"], meshes["body_faces"]
    lv, lf = meshes["lung_verts"], meshes["lung_faces"]
    hv, hf = meshes["heart_verts"], meshes["heart_faces"]
    sv, sf = meshes["bone_verts"], meshes["bone_faces"]

    txt = ctx["full_text"]
    dx = ctx["dx"]
    cxr_probs: dict[str, float] = ctx["cxr_probs"]
    cites = ctx["citations"] or "[E1]"

    has_cardio = _has_positive_mention(txt, ("cardiomegaly", "enlarged heart", "enlarged cardiac")) or (
        cxr_probs.get("Cardiomegaly", 0.0) >= 0.52
    )
    has_effusion = _has_positive_mention(txt, ("effusion",)) or (cxr_probs.get("Effusion", 0.0) >= 0.52)
    has_atelectasis = _has_positive_mention(txt, ("atelectasis",)) or (cxr_probs.get("Atelectasis", 0.0) >= 0.52)
    has_fibrosis = _has_positive_mention(txt, ("fibrosis", "emphysema", "copd", "interstitial")) or (
        cxr_probs.get("Fibrosis", 0.0) >= 0.52 or cxr_probs.get("Emphysema", 0.0) >= 0.52
    )
    has_opacity = _has_positive_mention(txt, ("opacity", "infiltrat", "consolidat", "pneumonia", "edema")) or (
        cxr_probs.get("Lung Opacity", 0.0) >= 0.52 or cxr_probs.get("Consolidation", 0.0) >= 0.52
    )
    has_nodule = _has_positive_mention(txt, ("nodule", "granuloma", "mass", "calcified")) or (
        cxr_probs.get("Nodule", 0.0) >= 0.52
    )
    is_normal = ctx["ran"] and (
        any(k in dx.lower() for k in ("normal", "no acute", "no evidence", "no significant"))
        and not (has_cardio or has_effusion or has_atelectasis or has_opacity)
    )

    right_only = "right" in txt and "left" not in txt
    left_only = "left" in txt and "right" not in txt

    hot_lobes: set[str] = set()
    if ctx["ran"] and not is_normal:
        if has_fibrosis:
            hot_lobes.update({"RUL", "RML", "LUL", "RLL", "LLL"})
        if has_atelectasis or has_effusion or has_opacity:
            if left_only:
                hot_lobes.add("LLL")
            elif right_only:
                hot_lobes.add("RLL")
            else:
                hot_lobes.update({"RLL", "LLL"})
        if has_nodule:
            hot_lobes.add("LUL" if left_only else "RUL")

    fig = go.Figure()

    # 1. Realistic 3D Human Lungs (vertex-colored by diseased anatomical lobe!)
    if len(lv) > 0:
        vcols = _color_real_lungs_by_region(lv, hot_lobes) if hot_lobes else None
        _add_mesh(
            fig, lv[:, 0], lv[:, 1], lv[:, 2], lf[:, 0], lf[:, 1], lf[:, 2],
            name="3D Human Lungs (Highlighted = Affected Lobe)" if hot_lobes else "3D Human Lungs (Clear)",
            color="#38bdf8",
            opacity=0.38 if hot_lobes else 0.30,
            hover_text="Anatomical 3D Human Lungs mapped from CXR findings",
            vertexcolor=vcols,
        )

    # 3. Realistic 3D Heart (scales up & glows bright red when Cardiomegaly detected!)
    if len(hv) > 0:
        h_verts = hv.copy()
        if ctx["ran"] and has_cardio:
            hc = h_verts.mean(axis=0)
            h_verts = (h_verts - hc) * 1.24 + hc
        cardio_p = cxr_probs.get("Cardiomegaly", 0.0)
        h_name = "Heart (ENLARGED — Cardiomegaly)" if (ctx["ran"] and has_cardio) else "Heart (Normal Silhouette)"
        h_hover = (
            f"<b>Enlarged Heart (Cardiomegaly)</b><br>TorchXRayVision p={cardio_p:.2f} · Evidence {cites}"
            if (ctx["ran"] and has_cardio)
            else "Normal Cardiac Silhouette"
        )
        _add_mesh(
            fig, h_verts[:, 0], h_verts[:, 1], h_verts[:, 2], hf[:, 0], hf[:, 1], hf[:, 2],
            name=h_name,
            color="#ef4444" if (ctx["ran"] and has_cardio) else "#fb7185",
            opacity=0.84 if (ctx["ran"] and has_cardio) else 0.45,
            hover_text=h_hover,
            specular=0.5,
        )

    # 4. Clean Continuous Skeleton (off by default or subtle so organs shine — 1 click in legend to toggle!)
    if len(sv) > 0:
        _add_mesh(
            fig, sv[:, 0], sv[:, 1], sv[:, 2], sf[:, 0], sf[:, 1], sf[:, 2],
            name="Ribcage & Spine (Click Legend to Toggle)",
            color="#e2e8f0",
            opacity=0.16,
            hover_text="Thoracic Spine & Ribcage",
            visible="legendonly",
        )

    # 5. Glowing 3D Problem Callout Pins pointing straight to the affected organ/lobe
    x_min, x_max = float(lv[:, 0].min()), float(lv[:, 0].max())
    y_min, y_max = float(lv[:, 1].min()), float(lv[:, 1].max())
    z_min, z_max = float(lv[:, 2].min()), float(lv[:, 2].max())
    y_mid = (y_min + y_max) / 2.0

    if ctx["ran"]:
        if is_normal:
            _add_lesion_pin(
                fig,
                pos=((x_min + x_max) / 2.0, y_min - 10.0, z_max + 10.0),
                label="No Acute Cardiopulmonary Abnormality",
                detail=f"Diagnosis: {dx} · Evidence {cites}",
                color="#22c55e",
                radius=8.5,
                anchor_offset=(35.0, -30.0, 22.0),
            )
        else:
            pins = 0
            if has_cardio and len(hv) > 0:
                hc = hv.mean(axis=0)
                cardio_p = cxr_probs.get("Cardiomegaly", 0.0)
                _add_lesion_pin(
                    fig,
                    pos=(float(hc[0]), float(hc[1]) - 22.0, float(hc[2])),
                    label=f"Cardiomegaly (p={cardio_p:.2f})" if cardio_p else "Cardiomegaly",
                    detail=f"Enlarged cardiac silhouette · Evidence {cites}",
                    color="#ef4444",
                    radius=11.0,
                    anchor_offset=(70.0, -55.0, -15.0),
                )
                pins += 1
            if has_effusion:
                ex = x_min + (0.76 if left_only else 0.24) * (x_max - x_min)
                ez = z_min + 0.14 * (z_max - z_min)
                _add_lesion_pin(
                    fig,
                    pos=(ex, y_mid, ez),
                    label="Pleural Effusion",
                    detail=f"Costophrenic fluid accumulation · Evidence {cites}",
                    color="#818cf8",
                    radius=11.0,
                    anchor_offset=(60.0 if left_only else -75.0, -40.0, -10.0),
                )
                pins += 1
            if has_atelectasis:
                ax = x_min + (0.74 if left_only else 0.26) * (x_max - x_min)
                az = z_min + 0.28 * (z_max - z_min)
                _add_lesion_pin(
                    fig,
                    pos=(ax, y_mid, az),
                    label="Pulmonary Atelectasis & Opacity",
                    detail=f"TorchXRayVision p={cxr_probs.get('Atelectasis', 0):.2f} · Evidence {cites}",
                    color="#ff3b5c",
                    radius=11.5,
                    anchor_offset=(65.0 if left_only else -85.0, -45.0, 10.0),
                )
                pins += 1
            if has_nodule:
                nx = x_min + (0.72 if left_only else 0.28) * (x_max - x_min)
                nz = z_min + 0.68 * (z_max - z_min)
                _add_lesion_pin(
                    fig,
                    pos=(nx, y_mid, nz),
                    label="Focal Nodule / Granuloma",
                    detail=f"Focal pulmonary density · Evidence {cites}",
                    color="#f59e0b",
                    radius=10.5,
                    anchor_offset=(60.0 if left_only else -75.0, -40.0, 22.0),
                )
                pins += 1
            if (has_opacity or has_fibrosis) and pins == 0:
                px = x_min + (0.72 if left_only else 0.28) * (x_max - x_min)
                pz = z_min + 0.52 * (z_max - z_min)
                _add_lesion_pin(
                    fig,
                    pos=(px, y_mid, pz),
                    label=dx[:38] or "Pulmonary Opacity / Fibrosis",
                    detail=f"Parenchymal abnormality · Evidence {cites}",
                    color="#ff3b5c",
                    radius=11.5,
                    anchor_offset=(65.0 if left_only else -80.0, -45.0, 20.0),
                )

    subtitle = (
        f"3D Realistic Human Thorax Model (Mapped from 2D CXR) · Diagnosis: {dx} · Drag to rotate"
        if ctx["ran"]
        else "3D Realistic Human Torso, Lungs & Heart · Run Agent to highlight diseased organ/lobe"
    )
    return _apply_medical_layout(fig, f"3D Organ Problem Map — {manifest.case_id}", subtitle)


# ---------------------------------------------------------------------------
# Mode 3: Real MRI-Segmented Human Brain, Lumbar Spine, Abdomen & Knee Atlases
#         (BodyParts3D — DBCLS / University of Tokyo, CC BY-SA 2.1 JP)
# ---------------------------------------------------------------------------
def _format_pin_label(text: str, fallback: str, max_line: int = 24, max_lines: int = 2) -> str:
    """Wrap clinical diagnosis text cleanly on word boundaries without dangling prepositions."""
    raw = (text or fallback).strip()
    if not raw:
        raw = fallback
    words = raw.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_line:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    cur = ""
                    break
            cur = w[:max_line]
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if lines:
        dangling = {"with", "of", "in", "and", "or", "for", "to", "by", "the", "a", "an", "on"}
        last_words = lines[-1].split()
        while len(last_words) > 1 and last_words[-1].lower().rstrip(",;:") in dangling:
            last_words.pop()
        if len(last_words) == 1 and last_words[0].lower().rstrip(",;:") in dangling and len(lines) > 1:
            lines.pop()
        else:
            lines[-1] = " ".join(last_words)
    return "<br>".join(lines) if lines else fallback


def _blend_hex(hex_a: str, hex_b: str, t: float) -> str:
    """Linearly interpolate two #rrggbb hex colors by factor t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    ra, ga, ba = int(hex_a[1:3], 16), int(hex_a[3:5], 16), int(hex_a[5:7], 16)
    rb, gb, bb = int(hex_b[1:3], 16), int(hex_b[3:5], 16), int(hex_b[5:7], 16)
    r = int(round(ra + (rb - ra) * t))
    g = int(round(ga + (gb - ga) * t))
    b = int(round(ba + (bb - ba) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _color_knee_trabecular_zone(verts: np.ndarray, bone_role: str, target_hex: str) -> list[str]:
    """Smoothly shade distal femoral condyles / proximal tibial plateau to show trabecular BMD loss."""
    base_hex = "#ebe4d5"
    zs = verts[:, 2]
    colors: list[str] = []
    for z in zs:
        zf = float(z)
        if bone_role == "femur":
            # Distal femoral condyles sit between Z=1..68 mm; cortical shaft extends upward to Z=198 mm
            t = max(0.0, min(1.0, (78.0 - zf) / 52.0))
        else:
            # Proximal tibial plateau sits between Z=-55..4 mm; shaft extends downward to Z=-183 mm
            t = max(0.0, min(1.0, (zf + 68.0) / 52.0))
        colors.append(_blend_hex(base_hex, target_hex, t * 0.92))
    return colors


def _build_3d_brain_atlas(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    txt = (ctx["full_text"] + " " + manifest.clinical_context.chief_complaint + " " + manifest.clinical_context.history).lower()
    dx = ctx["dx"]
    cites = ctx["citations"] or "[E1][E2]"
    fig = go.Figure()

    atlas = _load_anatomy_atlas("brain_neuro")
    if atlas is None:
        return _apply_medical_layout(go.Figure(), f"3D Brain Lesion Map — {manifest.case_id}", "Brain 3D atlas unavailable")

    vent_hot = ctx["ran"] and any(k in txt for k in ("ventric", "hydrocephal", "shunt"))
    deep_hot = ctx["ran"] and any(k in txt for k in ("basal gangl", "hypothalam", "pituitary", "sellar", "chiasm", "thalam"))

    # 1. Cerebral Cortex (Real MRI-segmented Gyri & Sulci — translucent to show internal structures!)
    if "cortex" in atlas:
        v, f = atlas["cortex"]
        _add_part_mesh(
            fig, v, f,
            name="Cerebral Cortex (Gyri & Sulci)",
            color="#38bdf8",
            opacity=0.22,
            hover_text="Real Human Cerebral Cortex (BodyParts3D MRI Atlas)",
            specular=0.45,
        )

    # 2. Cerebellum
    if "cerebellum" in atlas:
        v, f = atlas["cerebellum"]
        _add_part_mesh(
            fig, v, f,
            name="Cerebellum",
            color="#94a3b8",
            opacity=0.58,
            hover_text="Cerebellum",
            specular=0.35,
        )

    # 3. Brainstem
    if "brainstem" in atlas:
        v, f = atlas["brainstem"]
        _add_part_mesh(
            fig, v, f,
            name="Brainstem (Midbrain/Pons/Medulla)",
            color="#cbd5e1",
            opacity=0.68,
            hover_text="Brainstem",
            specular=0.35,
        )

    # 4. Ventricular System (expands & glows amber if ventriculomegaly / hydrocephalus!)
    if "ventricles" in atlas:
        v, f = atlas["ventricles"]
        if vent_hot:
            vc = v.mean(axis=0)
            v = (v - vc) * 1.12 + vc
        _add_part_mesh(
            fig, v, f,
            name="Ventricular System (ENLARGED)" if vent_hot else "Ventricular System",
            color="#f59e0b" if vent_hot else "#818cf8",
            opacity=0.86 if vent_hot else 0.56,
            hover_text="Lateral, 3rd & 4th Ventricles (Dilated)" if vent_hot else "Lateral, 3rd & 4th Ventricles",
            specular=0.50,
        )

    # 5. Deep Nuclei (Basal Ganglia, Thalamus, Hypothalamus)
    if "deep_nuclei" in atlas:
        v, f = atlas["deep_nuclei"]
        _add_part_mesh(
            fig, v, f,
            name="Deep Nuclei / Basal Ganglia (Target)" if deep_hot else "Deep Nuclei & Basal Ganglia",
            color="#fb7185" if deep_hot else "#c084fc",
            opacity=0.90 if deep_hot else 0.52,
            hover_text="Basal Ganglia / Thalamus / Hypothalamic Zone",
            specular=0.50,
        )

    if ctx["ran"]:
        is_right = "right" in txt and "left" not in txt
        side_x = -1.0 if is_right else 1.0  # -X = Patient Right, +X = Patient Left

        if "basal gangl" in txt:
            l_pos = (-16.0 if is_right or "left" not in txt else 16.0, -14.0, 2.0)
            l_detail = f"Deep basal ganglia / suprasellar mass · CT/MRI + Pathology {cites}"
        elif any(k in txt for k in ("hypothalam", "pituitary", "sellar", "chiasm", "neurohypophysis")):
            l_pos = (0.0, -18.0, -14.0)
            l_detail = f"Deep sellar / hypothalamic region · MRI + Pathology {cites}"
        elif vent_hot:
            l_pos = (-16.0 if is_right else 16.0, -6.0, 14.0)
            l_detail = f"Ventricular dilatation / shunt monitoring · Longitudinal CT {cites}"
        elif any(k in txt for k in ("nasal", "sinus", "ethmoid", "ent", "orbit")):
            l_pos = (0.0, -70.0, -22.0)
            l_detail = f"Anterior sinonasal / skull-base region · Longitudinal CT {cites}"
        elif "meningioma" in txt or "dura" in txt or "frontal" in txt:
            l_pos = (36.0 * side_x, -46.0, 42.0)
            l_detail = f"Extra-axial dural / convexity mass · CT/MRI + Pathology {cites}"
        elif "parietal" in txt:
            l_pos = (42.0 * side_x, 22.0, 46.0)
            l_detail = f"Parietal lobe lesion · MRI/CT {cites}"
        else:
            l_pos = (0.0, -14.0, 12.0)
            l_detail = f"Intracranial lesion · MRI/CT + Pathology {cites}"

        short_lbl = _format_pin_label(dx, "Intracranial Lesion")
        off_x = -68.0 if l_pos[0] < 0 else 68.0
        _add_lesion_pin(
            fig,
            pos=l_pos,
            label=short_lbl,
            detail=l_detail,
            color="#ff3b5c",
            radius=9.5,
            anchor_offset=(off_x, -52.0, 42.0),
            textposition="top center",
        )

    subtitle = (
        f"Real 3D Human Brain Anatomy (BodyParts3D MRI Atlas) · Diagnosis: {dx} · Drag to rotate"
        if ctx["ran"]
        else "Real 3D Human Brain, Ventricles, Cerebellum & Brainstem · Run Agent to pinpoint lesion"
    )
    return _apply_medical_layout(
        fig, f"3D Brain Lesion Map — {manifest.case_id}", subtitle, camera_eye=dict(x=1.55, y=-1.75, z=0.45)
    )


def _build_3d_abdomen_or_spine_atlas(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    txt = (ctx["full_text"] + " " + manifest.clinical_context.chief_complaint + " " + manifest.clinical_context.history).lower()
    dx = ctx["dx"]
    cites = ctx["citations"] or "[E1][E2]"
    fig = go.Figure()

    if any(k in txt for k in ("spine", "lumbar", "vertebr", "pedicle", "sacr", "s1")):
        atlas = _load_anatomy_atlas("lumbar_spine")
        if atlas is None:
            return _apply_medical_layout(go.Figure(), f"3D Lumbar Spine — {manifest.case_id}", "Lumbar spine 3D atlas unavailable")

        # Detect exact vertebral levels mentioned in clinical history or diagnosis (e.g., L4, L5, S1)
        mentioned_levels = {f"L{m}" for m in re.findall(r"\bl([1-5])\b", txt)}
        if re.search(r"\bs1\b|sacr", txt):
            mentioned_levels.add("sacrum")
        # If pedicle screws span L4 and S1, L5 is the bridged central level
        if "L4" in mentioned_levels and "sacrum" in mentioned_levels:
            mentioned_levels.add("L5")
        if ctx["ran"] and not mentioned_levels:
            mentioned_levels = {"L4", "L5"}

        target_centroids: list[np.ndarray] = []
        for level in ("L1", "L2", "L3", "L4", "L5", "sacrum"):
            if level not in atlas:
                continue
            v, f = atlas[level]
            is_hot = ctx["ran"] and (level in mentioned_levels)
            if is_hot:
                target_centroids.append(v.mean(axis=0))
            disp_name = "Sacrum (S1–S5)" if level == "sacrum" else f"Vertebra {level}"
            if is_hot:
                disp_name += " [Affected]"
            _add_part_mesh(
                fig, v, f,
                name=disp_name,
                color="#f97316" if is_hot else "#ebe4d5",
                opacity=0.95 if is_hot else 0.90,
                hover_text=f"Real Human {disp_name} (BodyParts3D)",
                specular=0.45,
            )

        if "discs" in atlas:
            v, f = atlas["discs"]
            _add_part_mesh(
                fig, v, f,
                name="Intervertebral Discs (L1–S1)",
                color="#38bdf8",
                opacity=0.68,
                hover_text="Lumbar Intervertebral Discs",
                specular=0.50,
            )

        if ctx["ran"]:
            if target_centroids:
                c_pt = np.mean(target_centroids, axis=0)
                pin_pos = (float(c_pt[0]), float(c_pt[1]) - 24.0, float(c_pt[2]))
            else:
                pin_pos = (0.0, -28.0, -10.0)
            short_lbl = _format_pin_label(dx, "Lumbar Spine Region")
            _add_lesion_pin(
                fig,
                pos=pin_pos,
                label=short_lbl,
                detail=f"Target levels ({', '.join(sorted(mentioned_levels))}) · CT + Pathology {cites}",
                color="#ff3b5c",
                radius=9.5,
                anchor_offset=(-92.0, -56.0, 34.0),
                textposition="top center",
            )

        title = f"3D Lumbar Spine Map — {manifest.case_id}"
        sub = f"Real 3D Human Lumbar Vertebrae L1–L5, Sacrum & Discs (BodyParts3D) · Diagnosis: {dx or 'Pending'}"
        return _apply_medical_layout(fig, title, sub, camera_eye=dict(x=1.45, y=-1.70, z=0.18))

    # --- REAL 3D ABDOMEN & VASCULAR ORGAN ATLAS ---
    atlas = _load_anatomy_atlas("abdomen_organs")
    if atlas is None:
        return _apply_medical_layout(go.Figure(), f"3D Abdominal Organ Map — {manifest.case_id}", "Abdomen 3D atlas unavailable")

    is_splenic_pancreas = any(k in txt for k in ("splenic", "spleen", "pancrea", "pseudocyst", "pseudoaneurysm"))
    is_renal = any(k in txt for k in ("kidney", "renal", "hydroureter", "hydronephro", "nephro", "ureter"))
    is_aaa = any(k in txt for k in ("aaa", "aort", "extravasation", "infrarenal"))
    is_duodenum = any(k in txt for k in ("duoden", "egd", "gastric", "ampull"))
    is_adrenal = any(k in txt for k in ("adrenal", "pheochromocytoma", "retroperiton"))
    is_liver = any(k in txt for k in ("liver", "hepat"))
    is_abdom_wall = any(k in txt for k in ("abdominal wall", "umbilic", "scar"))

    right_side = "right" in txt and "left" not in txt
    left_side = "left" in txt and "right" not in txt

    organ_specs = [
        ("liver", "Liver", "#b45309", 0.25, ctx["ran"] and is_liver),
        ("spleen", "Spleen", "#9333ea", 0.56, ctx["ran"] and ("spleen" in txt or "splenic" in txt)),
        ("pancreas", "Pancreas", "#eab308", 0.72, ctx["ran"] and (is_splenic_pancreas or is_duodenum)),
        ("right_kidney", "Right Kidney", "#38bdf8", 0.62, ctx["ran"] and is_renal and not left_side),
        ("left_kidney", "Left Kidney", "#38bdf8", 0.62, ctx["ran"] and is_renal and (left_side or not right_side)),
        ("right_adrenal", "Right Adrenal Gland", "#facc15", 0.76, ctx["ran"] and is_adrenal and not left_side),
        ("left_adrenal", "Left Adrenal Gland", "#facc15", 0.76, ctx["ran"] and is_adrenal and left_side),
        ("aorta", "Abdominal Aorta", "#dc2626", 0.60, ctx["ran"] and is_aaa),
        ("splenic_vessels", "Splenic Artery & Vein", "#f43f5e", 0.66, ctx["ran"] and ("splenic" in txt or "pseudoaneurysm" in txt)),
    ]

    for key, label, base_col, base_op, hot in organ_specs:
        if key not in atlas:
            continue
        v, f = atlas[key]
        col = "#ff2e4c" if hot else base_col
        op = 0.94 if hot else base_op
        disp = f"{label} [Affected]" if hot else label
        _add_part_mesh(
            fig, v, f,
            name=disp,
            color=col,
            opacity=op,
            hover_text=f"Real Human {disp} (BodyParts3D)",
            specular=0.46 if hot else 0.36,
        )

    if ctx["ran"]:
        if is_splenic_pancreas and "splenic_vessels" in atlas:
            c = atlas["splenic_vessels"][0].mean(axis=0)
            pin_pos = (float(c[0]), float(c[1]) - 10.0, float(c[2]))
            detail = f"Splenic artery / peripancreatic vascular lesion · Multi-Phase CT {cites}"
            off_x = 58.0
        elif is_renal:
            rk = "left_kidney" if left_side else "right_kidney"
            c = atlas[rk][0].mean(axis=0)
            pin_pos = (float(c[0]), float(c[1]) - 18.0, float(c[2]))
            detail = f"Renal / collecting system pathology · Multi-Phase CT {cites}"
            off_x = 60.0 if left_side else -60.0
        elif is_aaa and "aorta" in atlas:
            av = atlas["aorta"][0]
            # Infrarenal abdominal aorta lies in the lower third of the aortic segment
            pin_pos = (float(av[:, 0].mean()), float(av[:, 1].mean()) - 14.0, float(av[:, 2].min() + 0.28 * (av[:, 2].max() - av[:, 2].min())))
            detail = f"Infrarenal abdominal aortic aneurysm / extravasation · Contrast CT {cites}"
            off_x = 64.0
        elif is_duodenum and "pancreas" in atlas:
            pv = atlas["pancreas"][0]
            # Descending duodenum wraps right around the pancreatic head (-X side of pancreas)
            pin_pos = (float(pv[:, 0].min()) - 6.0, float(pv[:, 1].mean()) - 10.0, float(pv[:, 2].mean()) - 8.0)
            detail = f"Peri-ampullary / descending duodenal mass · CT + Pathology {cites}"
            off_x = -62.0
        elif is_abdom_wall:
            pin_pos = (0.0, -78.0, -35.0)
            detail = f"Anterior abdominal wall / umbilical mass · CT + Pathology {cites}"
            off_x = 62.0
        elif is_adrenal:
            ak = "left_adrenal" if left_side else "right_adrenal"
            c = atlas[ak][0].mean(axis=0)
            pin_pos = (float(c[0]), float(c[1]) - 14.0, float(c[2]))
            detail = f"Adrenal mass · CT + Pathology {cites}"
            off_x = 60.0 if left_side else -60.0
        else:
            c = atlas["liver"][0].mean(axis=0) if "liver" in atlas else np.zeros(3)
            pin_pos = (float(c[0]), float(c[1]) - 18.0, float(c[2]))
            detail = f"Abdominal lesion · CT + Pathology {cites}"
            off_x = -60.0

        short_lbl = _format_pin_label(dx, "Abdominal Lesion", max_line=24, max_lines=2)
        _add_lesion_pin(
            fig,
            pos=pin_pos,
            label=short_lbl,
            detail=detail,
            color="#ff3b5c",
            radius=11.0,
            anchor_offset=(off_x * 1.35, -58.0, 56.0),
            textposition="top center",
        )

    title = f"3D Abdominal & Vascular Organ Map — {manifest.case_id}"
    sub = f"Real 3D Liver, Spleen, Pancreas, Kidneys, Adrenals & Aorta (BodyParts3D) · Diagnosis: {dx or 'Pending'}"
    return _apply_medical_layout(fig, title, sub, camera_eye=dict(x=0.35, y=-2.15, z=0.24))


# ---------------------------------------------------------------------------
# Mode 4: Real 3D Knee Joint Anatomy Atlas (BodyParts3D — Osteoporosis X-Rays)
# ---------------------------------------------------------------------------
def _build_3d_knee_joint_atlas(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    txt = ctx["full_text"]
    ran = ctx["ran"]
    dx = ctx["dx"] or ""
    cites = ctx["citations"] or "[XRay]"

    atlas = _load_anatomy_atlas("knee_joint")
    if atlas is None:
        return _apply_medical_layout(go.Figure(), f"3D Knee Joint — {manifest.case_id}", "Knee 3D atlas unavailable")

    is_fracture_case = any(
        k in (manifest.case_id.lower() + " " + manifest.clinical_context.chief_complaint.lower() + " " + txt)
        for k in ("fractur", "trauma", "fall", "injury", "tibia", "fibula", "leg", "骨折", "外傷")
    ) and not any(k in (manifest.clinical_context.chief_complaint.lower() + " " + manifest.case_id.lower()) for k in ("osteo", "bmd", "骨質"))
    is_osteo = ran and not is_fracture_case and _has_positive_mention(txt, ("osteoporosis", "severe bone loss", "骨質疏鬆"))
    is_penia = ran and not is_fracture_case and not is_osteo and _has_positive_mention(txt, ("osteopenia", "low bmd", "low bone", "骨質減少"))
    is_oa_or_fx = ran and _has_positive_mention(txt, ("fractur", "cortical break", "displac", "osteoarthritis", "narrowing", "osteophyte", "骨折"))

    bmd_hex = "#ef4444" if (is_osteo or (is_fracture_case and is_oa_or_fx)) else ("#f59e0b" if is_penia else ("#fb923c" if is_oa_or_fx else None))

    # 1. Real Distal Femur (smooth trabecular BMD shading across femoral condyles when abnormal!)
    if "femur" in atlas:
        v, f = atlas["femur"]
        vcols = _color_knee_trabecular_zone(v, "femur", bmd_hex) if bmd_hex else None
        _add_part_mesh(
            fig, v, f,
            name="Distal Femur (Trabecular BMD Map)" if bmd_hex else "Distal Femur",
            color="#ebe4d5",
            opacity=0.94,
            hover_text="Real Human Distal Femur & Condyles (BodyParts3D)",
            specular=0.48,
            vertexcolor=vcols,
        )

    # 2. Real Proximal Tibia (smooth trabecular BMD shading across tibial plateau when abnormal!)
    if "tibia" in atlas:
        v, f = atlas["tibia"]
        vcols = _color_knee_trabecular_zone(v, "tibia", bmd_hex) if bmd_hex else None
        _add_part_mesh(
            fig, v, f,
            name="Proximal Tibia (Subchondral BMD)" if bmd_hex else "Proximal Tibia",
            color="#ebe4d5",
            opacity=0.94,
            hover_text="Real Human Proximal Tibia & Plateau (BodyParts3D)",
            specular=0.48,
            vertexcolor=vcols,
        )

    # 3. Real Proximal Fibula
    if "fibula" in atlas:
        v, f = atlas["fibula"]
        _add_part_mesh(
            fig, v, f,
            name="Proximal Fibula",
            color="#d6cec0",
            opacity=0.88,
            hover_text="Real Human Fibular Head & Shaft (BodyParts3D)",
            specular=0.42,
        )

    # 4. Real Patella (slightly translucent so femoral trochlea & joint line remain visible!)
    if "patella" in atlas:
        v, f = atlas["patella"]
        _add_part_mesh(
            fig, v, f,
            name="Patella (Kneecap)",
            color="#f5f0e6",
            opacity=0.72,
            hover_text="Real Human Patella (BodyParts3D)",
            specular=0.52,
        )

    if ran:
        if is_osteo:
            _add_lesion_pin(
                fig,
                pos=(6.0, -14.0, 6.0),
                label="Osteoporosis<br>(Severe Low BMD)",
                detail=f"Diffuse trabecular thinning across femoral condyles & tibial plateau · {cites}",
                color="#ff3b5c",
                radius=9.5,
                anchor_offset=(82.0, -35.0, 48.0),
                textposition="top center",
            )
        elif is_penia:
            _add_lesion_pin(
                fig,
                pos=(6.0, -14.0, 6.0),
                label="Osteopenia<br>(Reduced BMD)",
                detail=f"Mild-moderate bone mineral density reduction in knee trabeculae · {cites}",
                color="#f59e0b",
                radius=9.0,
                anchor_offset=(82.0, -35.0, 48.0),
                textposition="top center",
            )
        elif is_oa_or_fx:
            _add_lesion_pin(
                fig,
                pos=(10.0, -14.0, -28.0 if is_fracture_case else 2.0),
                label=_format_pin_label(dx, "Cortical Bone Fracture" if is_fracture_case else "Joint / Cortical Finding"),
                detail=f"{'Localized lower-limb cortical fracture' if is_fracture_case else 'Localized knee joint/cortical finding'} · {cites}",
                color="#ff3b5c" if is_fracture_case else "#fb923c",
                radius=9.5 if is_fracture_case else 9.0,
                anchor_offset=(82.0, -35.0, 44.0),
                textposition="top center",
            )
        else:
            fig.add_trace(
                go.Scatter3d(
                    x=[4.0], y=[-42.0], z=[24.0],
                    mode="markers+text",
                    name="Intact Cortical Bone" if is_fracture_case else "Normal Knee BMD",
                    marker=dict(size=9, color="#22c55e", line=dict(color="#ffffff", width=2)),
                    text=["<b>No Acute Fracture Identified</b>" if is_fracture_case else "<b>Normal Bone Density</b>"],
                    textposition="top center",
                    textfont=dict(size=12, color="#86efac"),
                    hoverinfo="text",
                    hovertext=f"{'No cortical fracture line identified' if is_fracture_case else 'No osteoporosis or fracture identified'} · {cites}",
                )
            )

    title = f"3D Knee Joint & Bone Density Map — {manifest.case_id}"
    sub = f"Real 3D Human Femur, Tibia, Fibula & Patella (BodyParts3D) · Diagnosis: {dx or 'Pending'}"
    return _apply_medical_layout(fig, title, sub, camera_eye=dict(x=-0.95, y=-1.95, z=0.18))


# ---------------------------------------------------------------------------
# 3D Mesh Fracture Engine (Physical Cortical Split, Solid Break Caps & Displacement)
# ---------------------------------------------------------------------------
def _transform_fragment(
    verts: np.ndarray,
    pivot: tuple[float, float, float],
    shift_xyz: tuple[float, float, float],
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
) -> np.ndarray:
    """Rotate 3D bone fragment around pivot (rx, ry in degrees) and translate by shift_xyz (mm)."""
    if len(verts) == 0:
        return verts
    p = np.asarray(pivot, dtype=np.float32)
    rel = verts.astype(np.float32) - p
    if abs(rx_deg) > 1e-3:
        a = np.deg2rad(rx_deg)
        ca, sa = float(np.cos(a)), float(np.sin(a))
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float32)
        rel = rel @ rx.T
    if abs(ry_deg) > 1e-3:
        b = np.deg2rad(ry_deg)
        cb, sb = float(np.cos(b)), float(np.sin(b))
        ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float32)
        rel = rel @ ry.T
    return rel + p + np.asarray(shift_xyz, dtype=np.float32)


def _compact_submesh(verts: np.ndarray, faces: np.ndarray, colors: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Re-index vertices/colors for a subset of triangles so Mesh3d stays compact."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), []
    uniq, inv = np.unique(faces.reshape(-1), return_inverse=True)
    sub_v = verts[uniq].astype(np.float32)
    sub_f = inv.reshape(-1, 3).astype(np.int32)
    sub_c = [colors[int(i)] for i in uniq]
    return sub_v, sub_f, sub_c


def _build_fracture_cap_and_rim(
    verts: np.ndarray,
    signed_dist: np.ndarray,
    band_mm: float = 5.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a solid cortical cross-section cap mesh + ordered 3D jagged rim loop along a snapped bone end."""
    mask = np.abs(signed_dist) <= band_mm
    rim_pts = verts[mask]
    if len(rim_pts) < 6:
        order = np.argsort(np.abs(signed_dist))[: max(6, min(24, len(verts)))]
        rim_pts = verts[order]
    center = rim_pts.mean(axis=0)
    angles = np.arctan2(rim_pts[:, 1] - center[1], rim_pts[:, 0] - center[0])
    # Bin into 28 angular sectors so the jagged rim loop is clean and non-self-intersecting
    n_bins = 28
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    ring_list: list[np.ndarray] = []
    for bi in range(n_bins):
        in_bin = (angles >= bins[bi]) & (angles < bins[bi + 1])
        if np.any(in_bin):
            pts_b = rim_pts[in_bin]
            # Pick outermost cortical point in each sector so the cap covers the full shaft width
            rad = np.linalg.norm(pts_b[:, :2] - center[:2], axis=1)
            ring_list.append(pts_b[int(np.argmax(rad))])
    if len(ring_list) < 4:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3), dtype=np.float32)

    ring = np.array(ring_list, dtype=np.float32)
    cap_v = np.vstack([center[None, :].astype(np.float32), ring])
    m = len(ring)
    cap_f = np.array([[0, 1 + i, 1 + ((i + 1) % m)] for i in range(m)], dtype=np.int32)
    rim_loop = np.vstack([ring, ring[0:1]])
    return cap_v, cap_f, rim_loop


def _add_fractured_bone_traces(
    fig: go.Figure,
    verts: np.ndarray,
    faces: np.ndarray,
    name: str,
    plane_z: float,
    slope_x: float = 0.16,
    slope_y: float = 0.10,
    jag_amp_mm: float = 2.6,
    shift_xyz: tuple[float, float, float] = (7.0, -2.0, -8.0),
    rx_deg: float = 0.0,
    ry_deg: float = -5.5,
    base_rgb: tuple[int, int, int] = (235, 228, 213),
    show_rim_legend: bool = False,
) -> tuple[float, float, float]:
    """Physically split a real 3D bone mesh into proximal + displaced distal fragments with crimson break caps."""
    xc, yc = float(verts[:, 0].mean()), float(verts[:, 1].mean())
    x_rel = verts[:, 0] - xc
    y_rel = verts[:, 1] - yc
    jag = jag_amp_mm * (0.60 * np.sin(0.24 * x_rel + 0.18 * y_rel) + 0.40 * np.cos(0.38 * x_rel - 0.27 * y_rel))
    z_cut = plane_z + slope_x * x_rel + slope_y * y_rel + jag
    d = verts[:, 2] - z_cut

    # Smooth ivory -> bright crimson cortical fracture stain within 18 mm of the break plane
    near_w = np.clip(1.0 - np.abs(d) / 18.0, 0.0, 1.0) ** 1.35
    br, bg, bb = base_rgb
    tr, tg, tb = 220, 38, 38  # crimson fracture zone
    cols: list[str] = []
    for w in near_w:
        r = int(round(br * (1.0 - w) + tr * w))
        g = int(round(bg * (1.0 - w) + tg * w))
        b = int(round(bb * (1.0 - w) + tb * w))
        cols.append(f"rgb({r},{g},{b})")

    tri_d = d[faces].mean(axis=1)
    prox_mask = tri_d >= 0.0
    dist_mask = ~prox_mask

    vp, fp, cp = _compact_submesh(verts, faces[prox_mask], cols)
    vd_raw, fd, cd = _compact_submesh(verts, faces[dist_mask], cols)

    # Surgically snap any straddling boundary vertices cleanly onto the jagged fracture surface (zero vertical spikes!)
    if len(vp) > 0:
        z_cut_p = plane_z + slope_x * (vp[:, 0] - xc) + slope_y * (vp[:, 1] - yc) + jag_amp_mm * (
            0.60 * np.sin(0.24 * (vp[:, 0] - xc) + 0.18 * (vp[:, 1] - yc))
            + 0.40 * np.cos(0.38 * (vp[:, 0] - xc) - 0.27 * (vp[:, 1] - yc))
        )
        vp[:, 2] = np.maximum(vp[:, 2], z_cut_p)
    if len(vd_raw) > 0:
        z_cut_d = plane_z + slope_x * (vd_raw[:, 0] - xc) + slope_y * (vd_raw[:, 1] - yc) + jag_amp_mm * (
            0.60 * np.sin(0.24 * (vd_raw[:, 0] - xc) + 0.18 * (vd_raw[:, 1] - yc))
            + 0.40 * np.cos(0.38 * (vd_raw[:, 0] - xc) - 0.27 * (vd_raw[:, 1] - yc))
        )
        vd_raw[:, 2] = np.minimum(vd_raw[:, 2], z_cut_d)

    # Compute real fracture centroid near the break plane as pivot
    near_pts = verts[np.abs(d) <= 8.0]
    pivot = tuple(float(x) for x in (near_pts.mean(axis=0) if len(near_pts) > 3 else [xc, yc, plane_z]))

    # Displace & angulate the distal fragment so the cortical break gap is unmistakably visible in 360° 3D!
    vd = _transform_fragment(vd_raw, pivot=pivot, shift_xyz=shift_xyz, rx_deg=rx_deg, ry_deg=ry_deg)

    # 1. Proximal Bone Fragment
    if len(fp) > 0:
        _add_part_mesh(
            fig, vp, fp,
            name=f"{name} (Proximal Fragment)",
            color="#ebe4d5",
            opacity=0.96,
            hover_text=f"{name} — Proximal Fragment above fracture line",
            specular=0.48,
            vertexcolor=cp,
        )

    # 2. Displaced Distal Bone Fragment
    if len(fd) > 0:
        _add_part_mesh(
            fig, vd, fd,
            name=f"{name} (Displaced Distal Fragment)",
            color="#ebe4d5",
            opacity=0.96,
            hover_text=f"{name} — Displaced & Angulated Distal Fragment",
            specular=0.48,
            vertexcolor=cd,
        )

    # 3. Solid crimson fracture cross-section end-caps + glowing jagged fracture rim lines on BOTH broken ends
    d_prox_v = d[np.unique(faces[prox_mask].reshape(-1))] if len(fp) > 0 else np.array([])
    d_dist_v = d[np.unique(faces[dist_mask].reshape(-1))] if len(fd) > 0 else np.array([])
    for frag_v, frag_d, is_prox in ((vp, d_prox_v, True), (vd, d_dist_v, False)):
        if len(frag_v) < 6:
            continue
        cap_v, cap_f, rim_loop = _build_fracture_cap_and_rim(frag_v, frag_d, band_mm=6.0)
        if len(cap_f) > 0:
            fig.add_trace(
                go.Mesh3d(
                    x=cap_v[:, 0], y=cap_v[:, 1], z=cap_v[:, 2],
                    i=cap_f[:, 0], j=cap_f[:, 1], k=cap_f[:, 2],
                    color="#b91c1c",
                    opacity=0.98,
                    hoverinfo="skip",
                    showlegend=False,
                    lighting=dict(ambient=0.55, diffuse=0.8, specular=0.25),
                )
            )
        if len(rim_loop) > 3:
            fig.add_trace(
                go.Scatter3d(
                    x=rim_loop[:, 0], y=rim_loop[:, 1], z=rim_loop[:, 2],
                    mode="lines",
                    name="Cortical Fracture Line" if (show_rim_legend and is_prox) else "",
                    showlegend=bool(show_rim_legend and is_prox),
                    line=dict(color="#ff2e4c", width=6),
                    hoverinfo="text",
                    hovertext=f"<b>{name} Cortical Fracture Edge</b>",
                )
            )
    return pivot


# ---------------------------------------------------------------------------
# Mode 5: Real 3D Full Lower-Leg (Tibia + Fibula) Fracture Atlas (BodyParts3D)
# ---------------------------------------------------------------------------
def _build_3d_lower_leg_fracture_atlas(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    txt = ctx["full_text"]
    ran = ctx["ran"]
    dx = ctx["dx"] or ""
    cites = ctx["citations"] or "[XRay]"

    atlas = _load_anatomy_atlas("lower_leg")
    if atlas is None:
        return _build_3d_knee_joint_atlas(manifest, ctx)

    is_fracture = ran and _has_positive_mention(txt, ("fractur", "displac", "cortical", "break", "tibia", "fibula", "骨折"))
    if "no fracture" in dx.lower() or "no acute" in dx.lower():
        is_fracture = False

    tib_v, tib_f = atlas["tibia"]
    fib_v, fib_f = atlas["fibula"]

    if is_fracture:
        # Physically snap & displace the real 3D Tibia shaft (matching displaced mid-shaft tibia/fibula fracture!)
        tib_piv = _add_fractured_bone_traces(
            fig, tib_v, tib_f,
            name="Tibia Shaft",
            plane_z=8.0,
            slope_x=0.22,
            slope_y=0.08,
            jag_amp_mm=3.2,
            shift_xyz=(8.5, -2.5, -9.0),
            rx_deg=1.5,
            ry_deg=-6.0,
            show_rim_legend=True,
        )
        # Crack & displace the adjacent Fibula shaft slightly lower
        _add_fractured_bone_traces(
            fig, fib_v, fib_f,
            name="Fibula Shaft",
            plane_z=-10.0,
            slope_x=-0.18,
            slope_y=0.10,
            jag_amp_mm=2.2,
            shift_xyz=(5.5, -1.5, -6.5),
            rx_deg=1.0,
            ry_deg=-4.5,
            base_rgb=(218, 210, 196),
            show_rim_legend=False,
        )
        # Crisp callout pointer aimed directly at the open 3D cortical fracture gap (no giant blob covering the break!)
        pin_pos = (tib_piv[0] + 4.0, tib_piv[1] - 2.0, tib_piv[2] - 4.0)
        tip = (pin_pos[0] + 95.0, pin_pos[1] - 35.0, pin_pos[2] + 38.0)
        fig.add_trace(
            go.Scatter3d(
                x=[pin_pos[0], tip[0]], y=[pin_pos[1], tip[1]], z=[pin_pos[2], tip[2]],
                mode="lines", line=dict(color="#fde047", width=4), hoverinfo="skip", showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[tip[0]], y=[tip[1]], z=[tip[2]],
                mode="markers+text",
                marker=dict(size=7, color="#fde047", line=dict(color="#0b1220", width=1.5)),
                text=[f"  {_format_pin_label(dx, 'Displaced Tibia/Fibula<br>Shaft Fracture')}"],
                textposition="top center",
                textfont=dict(color="#fef08a", size=12, family="Arial Black"),
                hoverinfo="text",
                hovertext=f"<b>Displaced Cortical Fracture Gap</b><br>Tibia & Fibula shaft break · {cites}",
                showlegend=False,
            )
        )
    else:
        _add_part_mesh(fig, tib_v, tib_f, name="Tibia (Intact)", color="#ebe4d5", opacity=0.95, hover_text="Real Human Tibia (BodyParts3D)", specular=0.48)
        _add_part_mesh(fig, fib_v, fib_f, name="Fibula (Intact)", color="#dad2c4", opacity=0.92, hover_text="Real Human Fibula (BodyParts3D)", specular=0.44)
        if ran:
            fig.add_trace(
                go.Scatter3d(
                    x=[12.0], y=[-25.0], z=[10.0],
                    mode="markers+text",
                    name="Intact Cortical Alignment",
                    marker=dict(size=9, color="#22c55e", line=dict(color="#ffffff", width=2)),
                    text=["<b>No Acute Fracture Identified</b>"],
                    textposition="top center",
                    textfont=dict(size=12, color="#86efac"),
                    hoverinfo="text",
                    hovertext=f"Intact tibia & fibula cortical margins · {cites}",
                )
            )

    title = f"3D Lower-Limb Tibia & Fibula Fracture Model — {manifest.case_id}"
    sub = f"Real MRI-Segmented Tibia & Fibula (BodyParts3D) · Physical 3D Break Visualization · Diagnosis: {dx or 'Pending'}"
    return _apply_medical_layout(fig, title, sub, camera_eye=dict(x=0.22, y=-2.45, z=0.10))


# ---------------------------------------------------------------------------
# Mode 6: Real 3D Hand, Wrist, Radius & Ulna Fracture Atlas (BodyParts3D)
# ---------------------------------------------------------------------------
def _build_3d_hand_wrist_atlas(manifest: CaseManifest, ctx: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    txt = ctx["full_text"]
    ran = ctx["ran"]
    dx = ctx["dx"] or ""
    cites = ctx["citations"] or "[XRay]"

    atlas = _load_anatomy_atlas("hand_wrist")
    if atlas is None:
        return _apply_medical_layout(go.Figure(), f"3D Hand & Wrist — {manifest.case_id}", "Hand/Wrist 3D atlas unavailable")

    is_fracture = ran and _has_positive_mention(txt, ("fractur", "displac", "cortical break", "colles", "scaphoid", "metacarp", "phalan", "骨折"))
    if "no fracture" in dx.lower() or "no acute" in dx.lower():
        is_fracture = False

    if is_fracture and "radius" in atlas:
        # Physically split the real Distal Radius ~20 mm proximal to radiocarpal joint (Colles' fracture!)
        rad_v, rad_f = atlas["radius"]
        frag_shift = (-5.5, -5.0, -7.5)
        frag_rx = 9.0
        frag_ry = -3.5
        rad_piv = _add_fractured_bone_traces(
            fig, rad_v, rad_f,
            name="Distal Radius",
            plane_z=75.0,
            slope_x=-0.16,
            slope_y=0.20,
            jag_amp_mm=2.5,
            shift_xyz=frag_shift,
            rx_deg=frag_rx,
            ry_deg=frag_ry,
            show_rim_legend=True,
        )
        # Keep Ulna intact for clear anatomical reference beside the snapped Radius
        if "ulna" in atlas:
            uv, uf = atlas["ulna"]
            _add_part_mesh(fig, uv, uf, name="Distal Ulna (Intact)", color="#dcd4c3", opacity=0.92, hover_text="Real Human Distal Ulna (BodyParts3D)", specular=0.44)

        # Shift attached wrist/hand bones slightly along with the displaced distal radius fragment (dorsal angulation!)
        hand_shift = (frag_shift[0] * 0.72, frag_shift[1] * 0.80, frag_shift[2] * 0.72)
        for key, label, col in (
            ("carpals", "Carpal Bones (Wrist)", "#f2eadc"),
            ("metacarpals", "Metacarpal Bones", "#e8e0cf"),
            ("phalanges", "Phalanges (Digits)", "#e2dac8"),
        ):
            if key not in atlas:
                continue
            v, f = atlas[key]
            vd = _transform_fragment(v, pivot=rad_piv, shift_xyz=hand_shift, rx_deg=frag_rx * 0.75, ry_deg=frag_ry * 0.75)
            _add_part_mesh(fig, vd, f, name=label, color=col, opacity=0.90, hover_text=f"Real Human {label} (BodyParts3D)", specular=0.46)

        # Clean callout pointer aimed directly at the open 3D distal radius cortical break
        pin_pos = (rad_piv[0] - 2.0, rad_piv[1] - 2.0, rad_piv[2] - 3.5)
        tip = (pin_pos[0] - 88.0, pin_pos[1] - 35.0, pin_pos[2] + 24.0)
        fig.add_trace(
            go.Scatter3d(
                x=[pin_pos[0], tip[0]], y=[pin_pos[1], tip[1]], z=[pin_pos[2], tip[2]],
                mode="lines", line=dict(color="#fde047", width=4), hoverinfo="skip", showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[tip[0]], y=[tip[1]], z=[tip[2]],
                mode="markers+text",
                marker=dict(size=7, color="#fde047", line=dict(color="#0b1220", width=1.5)),
                text=[f"  {_format_pin_label(dx, 'Displaced Distal<br>Radius Fracture')}"],
                textposition="top center",
                textfont=dict(color="#fef08a", size=12, family="Arial Black"),
                hoverinfo="text",
                hovertext=f"<b>Distal Radius Cortical Break</b><br>Dorsally displaced wrist fracture · {cites}",
                showlegend=False,
            )
        )
    else:
        part_specs = [
            ("radius", "Distal Radius", "#ebe4d5", 0.94, "Real Human Distal Radius (BodyParts3D)"),
            ("ulna", "Distal Ulna", "#ded6c5", 0.92, "Real Human Distal Ulna (BodyParts3D)"),
            ("carpals", "Carpal Bones (Wrist)", "#f2eadc", 0.90, "Real Human Carpal Bones (BodyParts3D)"),
            ("metacarpals", "Metacarpal Bones", "#e8e0cf", 0.92, "Real Human Metacarpals 1-5 (BodyParts3D)"),
            ("phalanges", "Phalanges (Digits)", "#e2dac8", 0.90, "Real Human Phalanges (BodyParts3D)"),
        ]
        for key, label, col, opa, hover in part_specs:
            if key not in atlas:
                continue
            v, f = atlas[key]
            _add_part_mesh(fig, v, f, name=label, color=col, opacity=opa, hover_text=hover, specular=0.48)
        if ran:
            fig.add_trace(
                go.Scatter3d(
                    x=[4.0], y=[-18.0], z=[42.0],
                    mode="markers+text",
                    name="Intact Cortical Alignment",
                    marker=dict(size=9, color="#22c55e", line=dict(color="#ffffff", width=2)),
                    text=["<b>No Acute Fracture Identified</b>"],
                    textposition="top center",
                    textfont=dict(size=12, color="#86efac"),
                    hoverinfo="text",
                    hovertext=f"Cortical margins intact across hand & wrist · {cites}",
                )
            )

    title = f"3D Hand, Wrist & Forearm Fracture Model — {manifest.case_id}"
    sub = f"Real MRI-Segmented Radius, Ulna, Carpals & Phalanges (BodyParts3D) · Diagnosis: {dx or 'Pending'}"
    return _apply_medical_layout(fig, title, sub, camera_eye=dict(x=-0.55, y=-2.38, z=0.14))


# ---------------------------------------------------------------------------
# Unified Entry Point Called by demo/app.py
# ---------------------------------------------------------------------------
def _apply_theme_to_3d_figure(fig: go.Figure, theme: str = "dark") -> go.Figure:
    """Restyle 3D Plotly canvas, legend & callout labels cleanly for Light Mode while keeping Dark Mode untouched."""
    if theme != "light":
        return fig
    cur_title = str(fig.layout.title.text or "").replace("#94a3b8", "#475569")
    fig.update_layout(
        title=dict(text=cur_title, font=dict(color="#0f172a", size=15)),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        scene=dict(bgcolor="#e8eef6"),
        legend=dict(
            bgcolor="rgba(255,255,255,0.90)",
            bordercolor="rgba(148,163,184,0.55)",
            borderwidth=1,
            font=dict(color="#1e293b", size=11),
        ),
    )
    for tr in fig.data:
        if tr.type == "scatter3d":
            if tr.line is not None and str(tr.line.color or "").lower() == "#fde047":
                tr.line.color = "#dc2626"
            if tr.marker is not None and str(tr.marker.color or "").lower() == "#fde047":
                tr.marker.color = "#dc2626"
                tr.marker.line = dict(color="#ffffff", width=1.5)
            if tr.textfont is not None:
                tc = str(tr.textfont.color or "").lower()
                if tc == "#fef08a":
                    tr.textfont.color = "#991b1b"
                elif tc == "#86efac":
                    tr.textfont.color = "#15803d"
    return fig


def build_case_3d_figure(
    case_dir: str | Path,
    manifest: CaseManifest,
    final_state: dict[str, Any] | None = None,
    theme: str = "dark",
) -> go.Figure:
    cdir = Path(case_dir)
    for s in manifest.studies:
        fpath = cdir / s.file_path
        if fpath.name.lower().endswith((".nii", ".nii.gz")):
            cache_path = fpath.parent / f".cache_3d_{MESH_CACHE_VERSION}_{fpath.stem}.npz"
            if fpath.exists() or cache_path.exists():
                return _apply_theme_to_3d_figure(build_3d_ct_figure(fpath, manifest, final_state=final_state), theme)

    ctx = _extract_diagnosis_context(final_state)
    # Exclude unrelated historical PACS distractor exams when selecting the primary 3D organ atlas
    primary_studies = [s for s in manifest.studies if "historical" not in s.description.lower()] or list(manifest.studies)
    primary_mods = {s.modality for s in primary_studies}
    all_hints = (
        ctx["full_text"]
        + " "
        + manifest.clinical_context.chief_complaint.lower()
        + " "
        + manifest.clinical_context.history.lower()
        + " "
        + " ".join(f"{s.modality} {s.view_or_phase} {s.description}".lower() for s in primary_studies)
    )

    is_osteo_case = any(k in all_hints for k in ("osteopor", "osteopen", "bmd", "t-score", "骨質"))
    if any(k in all_hints for k in ("hand", "wrist", "radius", "ulna", "metacarp", "carpal", "scaphoid", "phalan", "finger", "forearm", "手腕", "手部", "橈骨", "尺骨")) and "XRay" in primary_mods:
        fig = _build_3d_hand_wrist_atlas(manifest, ctx)
    elif "XRay" in primary_mods and not is_osteo_case and any(k in all_hints for k in ("fractur", "tibia", "fibula", "leg", "shaft", "ankle", "trauma", "骨折", "外傷")):
        fig = _build_3d_lower_leg_fracture_atlas(manifest, ctx)
    elif "XRay" in primary_mods or any(k in all_hints for k in ("knee", "osteopor", "osteopen", "tibia", "femur", "patella", "fibula", "leg fracture", "膝", "骨質")):
        fig = _build_3d_knee_joint_atlas(manifest, ctx)
    elif primary_mods == {"CXR"}:
        fig = _build_3d_thorax_real_anatomy(manifest, ctx)
    elif any(k in all_hints for k in ("spine", "lumbar", "vertebr", "pedicle", "sacr")) or re.search(r"\b(?:l[1-5]|s1)\b", all_hints):
        fig = _build_3d_abdomen_or_spine_atlas(manifest, ctx)
    elif any(
        k in all_hints
        for k in (
            "adrenal", "kidney", "renal", "hydroureter", "hydronephro", "abdom", "liver",
            "spleen", "splenic", "pancrea", "pseudocyst", "pseudoaneurysm", "aaa", "aort",
            "extravasation", "duoden", "umbilic", "pelvis", "egd",
        )
    ):
        fig = _build_3d_abdomen_or_spine_atlas(manifest, ctx)
    elif "MRI" in primary_mods or any(
        k in all_hints
        for k in (
            "brain", "mri head", "head ct", "glioma", "meningioma", "hypothalam", "cranial", "cerebr",
            "ventric", "hydrocephal", "shunt", "basal gangl", "sellar", "parietal", "nasal", "sinus",
        )
    ):
        fig = _build_3d_brain_atlas(manifest, ctx)
    else:
        fig = _build_3d_thorax_real_anatomy(manifest, ctx)
    return _apply_theme_to_3d_figure(fig, theme)
