"""Atomic medical tool registry with automatic call, image, and latency tracking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from agent.state import CaseManifest, CaseState, StudyItem, ToolCallLog
from tools.ct_processor import WindowPreset, build_ct_montage, fetch_ct_slices, load_nifti_volume, apply_hu_window
from tools.specialists import BiomedCLIPRanker, CXRSpecialist


class MedicalToolRegistry:
    """Case-scoped tool suite enforcing on-demand retrieval and efficiency telemetry."""

    def __init__(self, case_dir: str | Path, manifest: CaseManifest, state: CaseState) -> None:
        self.case_dir = Path(case_dir)
        self.manifest = manifest
        self.state = state
        self._studies: dict[str, StudyItem] = {s.study_id: s for s in manifest.studies}
        self._cxr_specialist: CXRSpecialist | None = None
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
