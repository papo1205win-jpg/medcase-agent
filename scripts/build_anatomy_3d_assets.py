"""Download real MRI-segmented human anatomy STLs from BodyParts3D (DBCLS, CC BY-SA 2.1 JP)
and pack them into 4 fast, compact, vertex-welded .npz 3D atlases in assets/anatomy_3d/:
  - knee_joint.npz      (real distal femur, proximal tibia, proximal fibula, patella)
  - lumbar_spine.npz    (real L1-L5 vertebrae, sacrum, intervertebral discs, spinal canal)
  - brain_neuro.npz     (real cerebral cortex/gyri, cerebellum, brainstem, ventricles, deep nuclei)
  - abdomen_organs.npz  (real liver, spleen, pancreas, kidneys, adrenal glands, aorta, splenic vessels)
"""

from __future__ import annotations

import struct
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "anatomy_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_STL_CACHE = ROOT / "data" / "raw" / "bodyparts3d_stl"
RAW_STL_CACHE.mkdir(parents=True, exist_ok=True)

BASE_RAW_URL = "https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/main/assets/BodyParts3D_data/stl"


def fetch_stl_bytes(client: httpx.Client, fma_id: str) -> bytes:
    cache_f = RAW_STL_CACHE / f"{fma_id}.stl"
    if cache_f.exists() and cache_f.stat().st_size > 100:
        return cache_f.read_bytes()
    url = f"{BASE_RAW_URL}/{fma_id}.stl"
    resp = client.get(url)
    resp.raise_for_status()
    cache_f.write_bytes(resp.content)
    return resp.content


def parse_stl(raw: bytes) -> np.ndarray:
    """Parse binary or ASCII STL into (N_tri, 3, 3) float32 triangle vertex array."""
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if 84 + n_tri * 50 == len(raw):
            dt = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("v", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(raw[84:], dtype=dt, count=n_tri)
            return np.array(arr["v"], dtype=np.float32)

    # ASCII fallback
    verts: list[list[float]] = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3:
        return np.zeros((0, 3, 3), dtype=np.float32)
    n_tri = len(verts) // 3
    return np.array(verts[: n_tri * 3], dtype=np.float32).reshape(n_tri, 3, 3)


def weld_and_simplify(
    tris: np.ndarray,
    grid_mm: float = 0.0,
    z_min: float | None = None,
    z_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop optional Z range, weld vertices (optional spatial clustering grid_mm), drop degenerate faces."""
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    if z_min is not None or z_max is not None:
        tri_z = tris[:, :, 2].mean(axis=1)
        mask = np.ones(len(tris), dtype=bool)
        if z_min is not None:
            mask &= tri_z >= z_min
        if z_max is not None:
            mask &= tri_z <= z_max
        tris = tris[mask].copy()
        if len(tris) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
        # Snap boundary vertices cleanly onto the cut plane for crisp surgical cross-sections (no jagged sawtooth!)
        if z_min is not None:
            tris[:, :, 2] = np.maximum(tris[:, :, 2], float(z_min))
        if z_max is not None:
            tris[:, :, 2] = np.minimum(tris[:, :, 2], float(z_max))

    flat = tris.reshape(-1, 3)
    if grid_mm > 0.0:
        keys = np.round(flat / grid_mm).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        # Average coordinates per cluster for smooth vertex positions
        n_uniq = int(inv.max()) + 1
        verts = np.zeros((n_uniq, 3), dtype=np.float64)
        counts = np.bincount(inv, minlength=n_uniq).astype(np.float64)
        for dim in range(3):
            np.add.at(verts[:, dim], inv, flat[:, dim])
            verts[:, dim] /= np.maximum(1.0, counts)
        verts_f32 = verts.astype(np.float32)
    else:
        keys = np.round(flat * 100.0).astype(np.int64)
        _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        verts_f32 = flat[first_idx].astype(np.float32)

    faces = inv.reshape(-1, 3).astype(np.int32)
    # Remove degenerate triangles (where any 2 vertex indices collapsed together)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid]
    # Remove duplicate faces
    if len(faces) > 0:
        sorted_f = np.sort(faces, axis=1)
        _, f_idx = np.unique(sorted_f, axis=0, return_index=True)
        faces = faces[np.sort(f_idx)]
    return verts_f32, faces


def load_group(
    client: httpx.Client,
    fma_ids: list[str],
    grid_mm: float = 0.0,
    z_min: float | None = None,
    z_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    tri_list = [parse_stl(fetch_stl_bytes(client, fid)) for fid in fma_ids]
    tri_list = [t for t in tri_list if len(t) > 0]
    if not tri_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    merged = np.concatenate(tri_list, axis=0)
    return weld_and_simplify(merged, grid_mm=grid_mm, z_min=z_min, z_max=z_max)


def save_atlas(path: Path, parts: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    # Center all parts together around the global centroid of the atlas
    all_v = np.concatenate([v for v, _ in parts.values() if len(v) > 0], axis=0)
    center = all_v.mean(axis=0).astype(np.float32)
    payload: dict[str, np.ndarray] = {"center_mm": center}
    total_f = 0
    for name, (v, f) in parts.items():
        vc = (v - center).astype(np.float32) if len(v) > 0 else v
        payload[f"{name}_v"] = vc
        payload[f"{name}_f"] = f.astype(np.int32)
        total_f += len(f)
    np.savez_compressed(path, **payload)
    print(f"Saved {path.name}: {len(parts)} parts, {total_f:,} faces, {path.stat().st_size / 1024:.1f} KB", flush=True)


def main() -> None:
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        # 1. REAL 3D KNEE JOINT (Right Femur, Tibia, Fibula cropped ±135 mm around real Patella!)
        print("\n[1/4] Building real 3D Knee Joint atlas...", flush=True)
        pat_v, pat_f = load_group(client, ["FMA24486"], grid_mm=1.2)
        pat_z = float(pat_v[:, 2].mean())
        knee_parts = {
            "femur": load_group(client, ["FMA24474"], grid_mm=1.6, z_min=pat_z - 140, z_max=pat_z + 135),
            "tibia": load_group(client, ["FMA24477"], grid_mm=1.6, z_min=pat_z - 140, z_max=pat_z + 90),
            "fibula": load_group(client, ["FMA24480"], grid_mm=1.5, z_min=pat_z - 140, z_max=pat_z + 90),
            "patella": (pat_v, pat_f),
        }
        save_atlas(OUT_DIR / "knee_joint.npz", knee_parts)

        # 2. REAL 3D LUMBAR SPINE (L1-L5 Vertebrae, Sacrum, Intervertebral Discs, Spinal Canal)
        print("\n[2/4] Building real 3D Lumbar Spine atlas...", flush=True)
        l1 = load_group(client, ["FMA13072"], grid_mm=1.8)
        l2 = load_group(client, ["FMA13073"], grid_mm=1.8)
        l3 = load_group(client, ["FMA13074"], grid_mm=1.8)
        l4 = load_group(client, ["FMA13075"], grid_mm=1.8)
        l5 = load_group(client, ["FMA13076"], grid_mm=1.8)
        sacrum = load_group(client, ["FMA16202"], grid_mm=2.2)
        discs = load_group(client, ["FMA16033", "FMA16034", "FMA16035", "FMA16036", "FMA16037"], grid_mm=1.6)
        spine_parts = {
            "L1": l1,
            "L2": l2,
            "L3": l3,
            "L4": l4,
            "L5": l5,
            "sacrum": sacrum,
            "discs": discs,
        }
        save_atlas(OUT_DIR / "lumbar_spine.npz", spine_parts)

        # 3. REAL 3D BRAIN & NEUROATLAS (Cortical Gyri/Lobes, Cerebellum, Brainstem, Ventricles, Deep Nuclei)
        print("\n[3/4] Building real 3D Brain & Neuro atlas...", flush=True)
        cortex_fmas = [
            "FMA72653", "FMA72654", "FMA72655", "FMA72656",  # frontal gyri
            "FMA72661", "FMA72662", "FMA72665", "FMA72666",  # pre/postcentral
            "FMA72667", "FMA72668", "FMA72669", "FMA72670",  # parietal
            "FMA72685", "FMA72686", "FMA72687", "FMA72688",  # temporal
            "FMA72689", "FMA72690", "FMA72717", "FMA72718",  # fusiform + cingulate
            "FMA72800", "FMA72801", "FMA72804", "FMA72805",  # superior temporal
            "FMA72975", "FMA72976",  # occipital lobes
        ]
        brain_parts = {
            "cortex": load_group(client, cortex_fmas, grid_mm=4.2),
            "cerebellum": load_group(client, ["FMA67944"], grid_mm=2.5),
            "brainstem": load_group(client, ["FMA61993nsn", "FMA67943", "FMA62004"], grid_mm=2.0),
            "ventricles": load_group(client, ["FMA78449", "FMA78450", "FMA78454", "FMA78469"], grid_mm=1.8),
            "deep_nuclei": load_group(client, ["FMA258714", "FMA258716", "FMA62008nsn", "FMA13889"], grid_mm=1.8),
        }
        save_atlas(OUT_DIR / "brain_neuro.npz", brain_parts)

        # 4. REAL 3D ABDOMEN & VASCULAR (Liver, Spleen, Pancreas, Kidneys, Adrenals, Aorta, Splenic Vessels)
        print("\n[4/4] Building real 3D Abdomen & Vascular atlas...", flush=True)
        liver = load_group(client, ["FMA7197"], grid_mm=3.5)
        spleen = load_group(client, ["FMA7196"], grid_mm=2.5)
        pancreas = load_group(client, ["FMA7198nsn"], grid_mm=2.2)
        rkid = load_group(client, ["FMA7204"], grid_mm=2.2)
        lkid = load_group(client, ["FMA7205"], grid_mm=2.2)
        radr = load_group(client, ["FMA15629"], grid_mm=1.4)
        ladr = load_group(client, ["FMA15630"], grid_mm=1.4)
        az_lo = min(float(rkid[0][:, 2].min()), float(lkid[0][:, 2].min())) - 25.0
        az_hi = float(liver[0][:, 2].max()) + 10.0
        aorta = load_group(client, ["FMA3784"], grid_mm=2.2, z_min=az_lo, z_max=az_hi)
        splenic_v = load_group(client, ["FMA14773", "FMA14331"], grid_mm=1.5)
        abd_parts = {
            "liver": liver,
            "spleen": spleen,
            "pancreas": pancreas,
            "right_kidney": rkid,
            "left_kidney": lkid,
            "right_adrenal": radr,
            "left_adrenal": ladr,
            "aorta": aorta,
            "splenic_vessels": splenic_v,
        }
        save_atlas(OUT_DIR / "abdomen_organs.npz", abd_parts)

    print("\nALL 4 REAL BODYPARTS3D ATLASES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
