"""Atomic medical tool registry with automatic call, image, and latency tracking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from agent.state import CaseManifest, CaseState, StudyItem, ToolCallLog
from tools.ct_processor import (
    WindowPreset,
    apply_hu_window,
    build_ct_montage,
    build_ct_mpr_view,
    detect_3d_lung_nodule_candidates,
    fetch_ct_slices,
    load_nifti_volume,
)
from tools.specialists import (
    BiomedCLIPRanker,
    BoneFractureSpecialist,
    CXRSpecialist,
    KneeOsteoporosisSpecialist,
    build_temporal_comparison_strip,
)


class MedicalToolRegistry:
    """Case-scoped tool suite enforcing on-demand retrieval and efficiency telemetry."""

    def __init__(self, case_dir: str | Path, manifest: CaseManifest, state: CaseState) -> None:
        self.case_dir = Path(case_dir)
        self.manifest = manifest
        self.state = state
        self._studies: dict[str, StudyItem] = {s.study_id: s for s in manifest.studies}
        self._cxr_specialist: CXRSpecialist | None = None
        self._knee_specialist: KneeOsteoporosisSpecialist | None = None
        self._fracture_specialist: BoneFractureSpecialist | None = None
        self._biomedclip: BiomedCLIPRanker | None = None

    def _log(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        t0: float,
        images_loaded: int = 0,
        summary: str = "",
    ) -> None:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.state.total_images_loaded += images_loaded
        self.state.tool_logs.append(
            ToolCallLog(
                step=len(self.state.tool_logs) + 1,
                tool_name=tool_name,
                arguments=arguments,
                images_loaded=images_loaded,
                latency_ms=round(latency_ms, 1),
                summary=summary,
            )
        )

    def _record_retrieved(self, study_id: str) -> StudyItem:
        if study_id not in self._studies:
            raise ValueError(f"Unknown study_id '{study_id}'. Available: {list(self._studies)}")
        if study_id not in self.state.retrieved_study_ids:
            self.state.retrieved_study_ids.append(study_id)
        return self._studies[study_id]

    def list_patient_studies(self) -> list[dict[str, Any]]:
        """Return lightweight metadata catalog only (0 images loaded)."""
        t0 = time.perf_counter()
        catalog = [
            {
                "study_id": s.study_id,
                "modality": s.modality,
                "view_or_phase": s.view_or_phase,
                "exam_date": s.exam_date,
                "num_slices": s.num_slices,
                "description": s.description,
            }
            for s in self.manifest.studies
        ]
        self._log("list_patient_studies", {}, t0, images_loaded=0, summary=f"Listed {len(catalog)} studies")
        return catalog

    def _safe_study_path(self, study: StudyItem) -> Path:
        """Resolve study file path and prevent path traversal outside case_dir."""
        base = self.case_dir.resolve()
        target = (base / study.file_path).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Unsafe file_path outside case directory: {study.file_path}")
        return target

    def fetch_image_view(self, study_id: str) -> Image.Image:
        """Load a single 2D study image (e.g. frontal/lateral CXR or pathology patch) on demand."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        img = Image.open(self._safe_study_path(study)).convert("RGB")
        self._log(
            "fetch_image_view",
            {"study_id": study_id},
            t0,
            images_loaded=1,
            summary=f"Loaded {study.modality} ({study.view_or_phase})",
        )
        return img

    def browse_ct_montage(
        self,
        study_id: str,
        window: WindowPreset = "lung",
        grid_size: int = 3,
        z_start: int | None = None,
        z_end: int | None = None,
    ) -> tuple[Image.Image, list[int]]:
        """Render a labeled 3x3 CT overview montage in 1 image call for fast volume triage."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        montage, indices = build_ct_montage(
            self._safe_study_path(study),
            window=window,
            grid_size=grid_size,
            z_start=z_start,
            z_end=z_end,
        )
        self._log(
            "browse_ct_montage",
            {"study_id": study_id, "window": window, "grid_size": grid_size, "z_start": z_start, "z_end": z_end},
            t0,
            images_loaded=1,
            summary=f"CT {window} montage covering slices {indices[0]}..{indices[-1]}",
        )
        return montage, indices

    def fetch_ct_slices(
        self,
        study_id: str,
        slice_indices: list[int],
        window: WindowPreset = "lung",
    ) -> list[tuple[int, Image.Image]]:
        """Retrieve targeted full-resolution CT slices."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        slices = fetch_ct_slices(self._safe_study_path(study), slice_indices=slice_indices, window=window)
        self._log(
            "fetch_ct_slices",
            {"study_id": study_id, "slice_indices": slice_indices, "window": window},
            t0,
            images_loaded=len(slices),
            summary=f"Fetched {len(slices)} full-res CT slices ({window} window)",
        )
        return slices

    def run_cxr_specialist(
        self,
        study_id: str,
        top_k: int = 6,
        return_cam: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], Image.Image | None]:
        """Run TorchXRayVision DenseNet on a chest radiograph (optionally returning Grad-CAM overlay)."""
        t0 = time.perf_counter()
        study = self._studies.get(study_id)
        if study is None:
            raise ValueError(f"Unknown study_id '{study_id}'.")
        if study.modality != "CXR":
            raise ValueError(
                f"run_cxr_specialist only supports modality='CXR', got '{study.modality}' for '{study_id}'."
            )
        study = self._record_retrieved(study_id)
        if self._cxr_specialist is None:
            self._cxr_specialist = CXRSpecialist()
        preds, cam_img = self._cxr_specialist.predict_with_cam(
            self._safe_study_path(study), top_k=top_k, generate_cam=return_cam
        )
        top_str = ", ".join(f"{p['pathology']}={p['probability']:.2f}" for p in preds[:3])
        self._log(
            "run_cxr_specialist",
            {"study_id": study_id, "top_k": top_k},
            t0,
            images_loaded=0,
            summary=f"TorchXRayVision top3: {top_str}",
        )
        if return_cam:
            return preds, cam_img
        return preds

    def rank_ct_slices_biomedclip(
        self,
        study_id: str,
        query: str,
        window: WindowPreset = "lung",
        sample_count: int = 36,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Use multi-prompt BiomedCLIP screening across mid-lung axial slices to localize nodules/lesions."""
        import numpy as np

        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        vol = load_nifti_volume(self._safe_study_path(study))
        depth = vol.shape[2]
        # Focus on thoracic lung parenchyma range (skip top/bottom 12% neck/abdomen slices)
        z_lo = int(depth * 0.12)
        z_hi = max(z_lo + 1, int(depth * 0.88))
        sampled_z = np.linspace(z_lo, z_hi, min(sample_count, z_hi - z_lo + 1), dtype=int).tolist()
        imgs = [apply_hu_window(vol[:, :, z], window=window) for z in sampled_z]

        if self._biomedclip is None:
            self._biomedclip = BiomedCLIPRanker()

        # Ensemble screening queries so subtle nodules, masses, and opacities are all captured
        queries = [
            query,
            "axial chest CT showing a small pulmonary nodule in the lung parenchyma",
            "axial chest CT showing lung mass consolidation or ground-glass opacity",
        ]
        agg_scores = np.zeros(len(imgs), dtype=np.float32)
        for q in queries:
            ranked_all = self._biomedclip.rank_images(imgs, query=q, top_k=len(imgs))
            for r in ranked_all:
                agg_scores[r["index"]] = max(agg_scores[r["index"]], float(r["score"]))

        # Select top-K well-spaced slices (non-maximum suppression across z-axis)
        min_gap = max(12, depth // 20)
        order = np.argsort(-agg_scores).tolist()
        results: list[dict[str, Any]] = []
        for idx in order:
            z_val = sampled_z[idx]
            if all(abs(z_val - r["slice_index"]) >= min_gap for r in results):
                results.append({"slice_index": z_val, "score": round(float(agg_scores[idx]), 4)})
                if len(results) >= top_k:
                    break

        self._log(
            "rank_ct_slices_biomedclip",
            {"study_id": study_id, "query": query, "window": window, "top_k": top_k},
            t0,
            images_loaded=0,
            summary=f"Top spaced slices for '{query[:30]}': {[r['slice_index'] for r in results]}",
        )
        return results

    def fetch_ct_mpr_crosshair(
        self,
        study_id: str,
        target_z_slices: list[int],
        window: WindowPreset = "lung",
    ) -> tuple[Image.Image, list[dict[str, Any]]]:
        """Detect real 3D (X,Y,Z) lung nodule candidates and render 3-plane Orthogonal MPR view."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        safe_path = self._safe_study_path(study)
        candidates = detect_3d_lung_nodule_candidates(safe_path, target_z_slices=target_z_slices, max_candidates=3)
        if candidates:
            top = candidates[0]
            mpr_img = build_ct_mpr_view(safe_path, z_idx=top["z"], x_idx=top["x"], y_idx=top["y"], window=window)
            note = f"3-plane {window} MPR centered at ({top['x']},{top['y']},{top['z']}) [{top['lobe']}, ~{top['diameter_mm']}mm]"
        else:
            z0 = int(target_z_slices[0]) if target_z_slices else 150
            mpr_img = build_ct_mpr_view(safe_path, z_idx=z0, window=window)
            note = f"3-plane {window} MPR centered at slice Z={z0}"
        self._log(
            "fetch_ct_mpr_crosshair",
            {"study_id": study_id, "target_z_slices": target_z_slices[:3], "window": window},
            t0,
            images_loaded=1,
            summary=note,
        )
        return mpr_img, candidates

    def run_knee_xray_specialist(
        self,
        study_id: str,
        return_cam: bool = True,
    ) -> tuple[list[dict[str, Any]], Image.Image | None]:
        """Run local DenseNet121 Knee Osteoporosis Specialist (Normal / Osteopenia / Osteoporosis) + Grad-CAM."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        if study.modality not in {"XRay"}:
            raise ValueError(f"run_knee_xray_specialist only supports modality='XRay', got '{study.modality}'")
        if self._knee_specialist is None:
            self._knee_specialist = KneeOsteoporosisSpecialist()
        if not self._knee_specialist.is_available():
            return [], None
        preds, cam_img = self._knee_specialist.predict_with_cam(
            self._safe_study_path(study), generate_cam=return_cam
        )
        top_str = ", ".join(f"{p['finding']}={p['probability']:.2f}" for p in preds)
        self._log(
            "run_knee_xray_specialist",
            {"study_id": study_id},
            t0,
            images_loaded=0,
            summary=f"KneeOsteoporosisNet: {top_str}",
        )
        return preds, cam_img

    def run_fracture_xray_specialist(
        self,
        study_id: str,
        return_cam: bool = True,
    ) -> tuple[list[dict[str, Any]], Image.Image | None]:
        """Run local DenseNet121 Bone Fracture Specialist (FracAtlas) + pixel-aligned Grad-CAM."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        if study.modality not in {"XRay"}:
            raise ValueError(f"run_fracture_xray_specialist only supports modality='XRay', got '{study.modality}'")
        if self._fracture_specialist is None:
            self._fracture_specialist = BoneFractureSpecialist()
        if not self._fracture_specialist.is_available():
            return [], None
        preds, cam_img = self._fracture_specialist.predict_with_cam(
            self._safe_study_path(study), generate_cam=return_cam
        )
        top = preds[0]
        summary = f"BoneFractureNet: {top['finding']} (p_frac={top['fracture_probability']:.2f}, th={top['threshold']:.2f})"
        self._log(
            "run_fracture_xray_specialist",
            {"study_id": study_id},
            t0,
            images_loaded=0,
            summary=summary,
        )
        return preds, cam_img

    def run_multimodal_specialist(
        self,
        study_id: str,
        candidate_diagnoses: list[str],
    ) -> list[dict[str, Any]]:
        """Run BiomedCLIP zero-shot differential scoring on MRI, Pathology, or 2D CT images."""
        t0 = time.perf_counter()
        study = self._record_retrieved(study_id)
        img = Image.open(self._safe_study_path(study)).convert("RGB")
        if self._biomedclip is None:
            self._biomedclip = BiomedCLIPRanker()
        scored = self._biomedclip.score_differentials(
            img,
            candidate_diagnoses=candidate_diagnoses,
            modality=f"{study.modality} ({study.view_or_phase})",
        )
        top_str = ", ".join(f"{r['diagnosis']}={r['probability']:.2f}" for r in scored[:3])
        self._log(
            "run_multimodal_specialist",
            {"study_id": study_id, "candidates": len(candidate_diagnoses)},
            t0,
            images_loaded=0,
            summary=f"BiomedCLIP differential match: {top_str}",
        )
        return scored

    def compare_temporal_exam(
        self,
        current_study_id: str,
        prior_study_id: str,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Compare current vs. prior studies across examination times (visual change map + quantitative Δp)."""
        t0 = time.perf_counter()
        cur = self._record_retrieved(current_study_id)
        pri = self._record_retrieved(prior_study_id)
        cur_path = self._safe_study_path(cur)
        pri_path = self._safe_study_path(pri)

        deltas: list[dict[str, Any]] = []
        delta_text = "Visual interval comparison"
        if cur.modality == "CXR" and pri.modality == "CXR":
            if self._cxr_specialist is None:
                self._cxr_specialist = CXRSpecialist()
            cur_preds = {p["pathology"]: p["probability"] for p in self._cxr_specialist.predict(cur_path, top_k=18)}
            pri_preds = {p["pathology"]: p["probability"] for p in self._cxr_specialist.predict(pri_path, top_k=18)}
            for name, cp in cur_preds.items():
                pp = pri_preds.get(name, 0.0)
                diff = round(cp - pp, 4)
                if max(cp, pp) >= 0.45 or abs(diff) >= 0.12:
                    trend = "NEW/WORSENED" if diff >= 0.12 else ("IMPROVED/RESOLVED" if diff <= -0.12 else "STABLE")
                    deltas.append(
                        {"pathology": name, "prior": pp, "current": cp, "delta": diff, "trend": trend}
                    )
            deltas.sort(key=lambda d: abs(d["delta"]), reverse=True)
            deltas = deltas[:6]
            if deltas:
                delta_text = "; ".join(
                    f"{d['pathology']}: {d['prior']:.2f}->{d['current']:.2f} ({d['trend']})" for d in deltas[:3]
                )
            else:
                delta_text = "No significant interval change across 18 chest pathologies"

        strip_img = build_temporal_comparison_strip(
            prior_path=pri_path,
            current_path=cur_path,
            prior_date=pri.exam_date,
            current_date=cur.exam_date,
            delta_summary=delta_text,
        )
        payload = {
            "current_study_id": current_study_id,
            "prior_study_id": prior_study_id,
            "prior_date": pri.exam_date,
            "current_date": cur.exam_date,
            "deltas": deltas,
            "summary": delta_text,
        }
        self._log(
            "compare_temporal_exam",
            {"current_study_id": current_study_id, "prior_study_id": prior_study_id},
            t0,
            images_loaded=1,
            summary=f"Temporal ({pri.exam_date}->{cur.exam_date}): {delta_text[:70]}",
        )
        return strip_img, payload
