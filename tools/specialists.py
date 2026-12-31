"""Lightweight medical specialist vision tools (TorchXRayVision + BiomedCLIP)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# Per-pathology operating-point calibration thresholds for TorchXRayVision densenet121-res224-all.
# Low-prevalence chronic classes (Fibrosis, Fracture, Hernia, Pleural_Thickening) have higher baseline
# scores (~0.50) on normal radiographs and require a stricter specificity threshold (0.58).
CXR_CALIBRATED_THRESHOLDS: dict[str, float] = {
    "Fibrosis": 0.58,
    "Fracture": 0.58,
    "Hernia": 0.58,
    "Pleural_Thickening": 0.58,
}
DEFAULT_CXR_THRESHOLD = 0.50


def filter_calibrated_cxr_positives(preds: list[dict]) -> list[dict]:
    """Return CXR pathology predictions exceeding their per-pathology calibrated threshold."""
    out: list[dict] = []
    for p in preds:
        name = str(p.get("pathology", ""))
        prob = float(p.get("probability", 0.0))
        thresh = CXR_CALIBRATED_THRESHOLDS.get(name, DEFAULT_CXR_THRESHOLD)
        if prob >= thresh:
            out.append(p)
    return out


class CXRSpecialist:
    """Lazy-loaded TorchXRayVision DenseNet classifier (18 chest pathologies)."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or os.getenv("SPECIALIST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            import torchxrayvision as xrv

            model = xrv.models.DenseNet(weights="densenet121-res224-all")
            model.eval().to(self.device)
            self._model = model

    @torch.inference_mode()
    def predict(self, image_path: str | Path, top_k: int = 6) -> list[dict]:
        """Return top-K chest X-ray pathology probabilities."""
        preds, _ = self.predict_with_cam(image_path, top_k=top_k, generate_cam=False)
        return preds

    @torch.inference_mode()
    def predict_with_cam(
        self,
        image_path: str | Path,
        top_k: int = 6,
        generate_cam: bool = True,
    ) -> tuple[list[dict], Image.Image | None]:
        """Return top-K chest X-ray pathology probabilities plus an aligned Grad-CAM heatmap overlay."""
        import matplotlib
        import torch.nn.functional as F
        import torchxrayvision as xrv
        from PIL import ImageDraw

        self._load()
        orig_gray = Image.open(image_path).convert("L")
        # Apply exact same center crop to the display image so the CAM aligns pixel-for-pixel
        w, h = orig_gray.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        cropped_pil = orig_gray.crop((left, top, left + side, top + side)).resize(
            (512, 512), Image.Resampling.LANCZOS
        )

        img = np.array(orig_gray, dtype=np.float32)
        img = xrv.datasets.normalize(img, 255.0)
        img = img[None, :, :]  # (1, H, W)
        transform = xrv.datasets.XRayCenterCrop()
        resizer = xrv.datasets.XRayResizer(224)
        img = resizer(transform(img))

        tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)
        fmap = F.relu(self._model.features(tensor), inplace=False)  # (1, C, 7, 7)
        pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).view(fmap.size(0), -1)
        logits = self._model.classifier(pooled)

        # Match TorchXRayVision's calibrated operating-point probability mapping
        if hasattr(self._model, "op_threshs") and self._model.op_threshs is not None:
            probs = xrv.models.op_norm(torch.sigmoid(logits), self._model.op_threshs)
        else:
            probs = torch.sigmoid(logits)
        preds_np = probs[0].detach().cpu().numpy()

        scored = [
            {"pathology": name, "probability": round(float(score), 4), "_idx": idx}
            for idx, (name, score) in enumerate(zip(self._model.pathologies, preds_np))
        ]
        scored.sort(key=lambda x: x["probability"], reverse=True)
        top_entry = scored[0]
        clean_scored = [{"pathology": x["pathology"], "probability": x["probability"]} for x in scored[:top_k]]

        cam_overlay: Image.Image | None = None
        if generate_cam:
            target_idx = int(top_entry["_idx"])
            weights = self._model.classifier.weight[target_idx]  # (C,)
            # Exact Grad-CAM for GAP + linear head: ReLU(sum_k w_k * A_k)
            cam_map = F.relu((fmap[0] * weights[:, None, None]).sum(dim=0))  # (7, 7)
            cam_up = F.interpolate(
                cam_map.unsqueeze(0).unsqueeze(0),
                size=(512, 512),
                mode="bicubic",
                align_corners=False,
            )[0, 0].detach().cpu().numpy()
            cam_up = np.clip(cam_up, 0.0, None)
            cmax = float(cam_up.max())
            if cmax > 1e-6:
                cam_norm = cam_up / cmax
            else:
                cam_norm = np.zeros_like(cam_up)

            # Blend vivid heatmap onto grayscale CXR (keep low activations transparent so lungs stay sharp)
            base_rgb = np.array(cropped_pil.convert("RGB"), dtype=np.float32) / 255.0
            heat_rgb = matplotlib.colormaps["turbo"](cam_norm)[:, :, :3].astype(np.float32)
            alpha = np.clip((cam_norm - 0.22) / 0.78, 0.0, 1.0) * 0.56
            blended = (1.0 - alpha[:, :, None]) * base_rgb + alpha[:, :, None] * heat_rgb
            cam_overlay = Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))

            # Clean clinical header banner using per-pathology calibrated thresholds
            draw = ImageDraw.Draw(cam_overlay)
            draw.rectangle([0, 0, 512, 34], fill=(11, 18, 32))
            cal_positives = filter_calibrated_cxr_positives(clean_scored)
            if cal_positives:
                banner_txt = f"Grad-CAM Saliency: {cal_positives[0]['pathology']} (p={cal_positives[0]['probability']:.2f} | POSITIVE)"
                banner_col = (254, 240, 138)
            else:
                banner_txt = f"Grad-CAM Screen: NEGATIVE (all 18 pathologies below threshold; max={top_entry['probability']:.2f})"
                banner_col = (148, 163, 184)
            draw.text((10, 10), banner_txt, fill=banner_col)

        return clean_scored, cam_overlay


class KneeOsteoporosisSpecialist:
    """Local PyTorch DenseNet121 specialist for Knee X-Ray BMD screening (Normal / Osteopenia / Osteoporosis) + Grad-CAM."""

    DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "models" / "knee_osteoporosis_densenet121.pt"

    def __init__(self, ckpt_path: str | Path | None = None, device: str | None = None) -> None:
        self.ckpt_path = Path(ckpt_path) if ckpt_path else self.DEFAULT_CKPT
        self.device = device or os.getenv("SPECIALIST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._classes: list[str] = ["Normal", "Osteopenia", "Osteoporosis"]

    def is_available(self) -> bool:
        return self.ckpt_path.exists()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch.nn as nn
        from torchvision import models

        payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self._classes = list(payload.get("classes") or ["Normal", "Osteopenia", "Osteoporosis"])
        arch = str(payload.get("arch", "densenet121_drop"))

        model = models.densenet121(weights=None)
        in_feats = model.classifier.in_features
        if arch == "densenet121_drop":
            model.classifier = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_feats, len(self._classes)))
        else:
            model.classifier = nn.Linear(in_feats, len(self._classes))

        raw_sd = payload["state_dict_fp16"]
        fp32_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_sd.items()}
        model.load_state_dict(fp32_sd, strict=True)
        model.eval().to(self.device)
        self._model = model

    @staticmethod
    def _preprocess_pil(image_path: str | Path, size: int = 256) -> Image.Image:
        from PIL import ImageOps

        gray = Image.open(image_path).convert("L")
        gray = ImageOps.autocontrast(gray, cutoff=1)
        w, h = gray.size
        side = max(w, h)
        canvas = Image.new("L", (side, side), color=0)
        canvas.paste(gray, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")

    @torch.inference_mode()
    def predict_with_cam(
        self,
        image_path: str | Path,
        generate_cam: bool = True,
    ) -> tuple[list[dict], Image.Image | None]:
        """Return calibrated Normal/Osteopenia/Osteoporosis probabilities + aligned knee Grad-CAM overlay."""
        import matplotlib
        import torch.nn.functional as F
        from PIL import ImageDraw
        from torchvision import transforms

        self._load()
        assert self._model is not None
        disp_pil = self._preprocess_pil(image_path, size=512)
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        tensor = tf(disp_pil).unsqueeze(0).to(self.device)
        fmap = F.relu(self._model.features(tensor), inplace=False)  # (1, C, 7, 7)
        pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).view(fmap.size(0), -1)
        logits_1 = self._model.classifier(pooled)

        # Horizontal-flip TTA for stable left/right knee probabilities
        fmap_flip = F.relu(self._model.features(torch.flip(tensor, dims=[3])), inplace=False)
        pooled_flip = F.adaptive_avg_pool2d(fmap_flip, (1, 1)).view(fmap_flip.size(0), -1)
        logits_2 = self._model.classifier(pooled_flip)

        probs = (0.5 * torch.softmax(logits_1, dim=-1) + 0.5 * torch.softmax(logits_2, dim=-1))[0].detach().cpu().numpy()
        scored = [
            {"finding": cls_name, "probability": round(float(prob), 4), "_idx": idx}
            for idx, (cls_name, prob) in enumerate(zip(self._classes, probs))
        ]
        scored.sort(key=lambda x: x["probability"], reverse=True)
        top_entry = scored[0]
        clean_scored = [{"finding": x["finding"], "probability": x["probability"]} for x in scored]

        cam_overlay: Image.Image | None = None
        if generate_cam:
            target_idx = int(top_entry["_idx"])
            lin = self._model.classifier[-1] if hasattr(self._model.classifier, "__getitem__") else self._model.classifier
            weights = lin.weight[target_idx]
            cam_map = F.relu((fmap[0] * weights[:, None, None]).sum(dim=0))
            cam_up = F.interpolate(
                cam_map.unsqueeze(0).unsqueeze(0), size=(512, 512), mode="bicubic", align_corners=False
            )[0, 0].detach().cpu().numpy()
            cam_up = np.clip(cam_up, 0.0, None)
            cmax = float(cam_up.max())
            cam_norm = (cam_up / cmax) if cmax > 1e-6 else np.zeros_like(cam_up)

            base_rgb = np.array(disp_pil, dtype=np.float32) / 255.0
            heat_rgb = matplotlib.colormaps["turbo"](cam_norm)[:, :, :3].astype(np.float32)
            alpha = np.clip((cam_norm - 0.20) / 0.80, 0.0, 1.0) * 0.56
            blended = (1.0 - alpha[:, :, None]) * base_rgb + alpha[:, :, None] * heat_rgb
            cam_overlay = Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))

            draw = ImageDraw.Draw(cam_overlay)
            draw.rectangle([0, 0, 512, 34], fill=(11, 18, 32))
            is_low_bmd = top_entry["finding"] in {"Osteopenia", "Osteoporosis"}
            draw.text(
                (10, 10),
                f"Knee BMD Grad-CAM: {top_entry['finding']} (p={top_entry['probability']:.2f} | {'LOW BMD' if is_low_bmd else 'NORMAL'})",
                fill=(254, 240, 138) if is_low_bmd else (134, 239, 172),
            )

        return clean_scored, cam_overlay


class BoneFractureSpecialist:
    """Local PyTorch DenseNet121 Bone Fracture Specialist trained on FracAtlas (4,083 X-rays) + Grad-CAM."""

    DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "models" / "bone_fracture_densenet121.pt"

    def __init__(self, ckpt_path: str | Path | None = None, device: str | None = None) -> None:
        self.ckpt_path = Path(ckpt_path) if ckpt_path else self.DEFAULT_CKPT
        self.device = device or os.getenv("SPECIALIST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._classes: list[str] = ["No_Fracture", "Fractured"]
        self._threshold: float = 0.50

    def is_available(self) -> bool:
        return self.ckpt_path.exists()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch.nn as nn
        from torchvision import models

        payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self._classes = list(payload.get("classes") or ["No_Fracture", "Fractured"])
        self._threshold = float(payload.get("calibrated_threshold", 0.50))
        arch = str(payload.get("arch", "densenet121_drop"))

        model = models.densenet121(weights=None)
        in_feats = model.classifier.in_features
        if arch == "densenet121_drop":
            model.classifier = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_feats, len(self._classes)))
        else:
            model.classifier = nn.Linear(in_feats, len(self._classes))

        raw_sd = payload["state_dict_fp16"]
        fp32_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_sd.items()}
        model.load_state_dict(fp32_sd, strict=True)
        model.eval().to(self.device)
        self._model = model

    @staticmethod
    def _preprocess_pil(image_path: str | Path, size: int = 256) -> Image.Image:
        from PIL import ImageFile, ImageOps

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        gray = Image.open(image_path).convert("L")
        gray = ImageOps.autocontrast(gray, cutoff=1)
        w, h = gray.size
        side = max(w, h)
        canvas = Image.new("L", (side, side), color=0)
        canvas.paste(gray, ((side - w) // 2, (side - h) // 2))
        return canvas.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")

    @torch.inference_mode()
    def predict_with_cam(
        self,
        image_path: str | Path,
        generate_cam: bool = True,
    ) -> tuple[list[dict], Image.Image | None]:
        """Return calibrated Fractured / No_Fracture probabilities + pixel-aligned fracture Grad-CAM overlay."""
        import matplotlib
        import torch.nn.functional as F
        from PIL import ImageDraw
        from torchvision import transforms

        self._load()
        assert self._model is not None
        disp_pil = self._preprocess_pil(image_path, size=512)
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        tensor = tf(disp_pil).unsqueeze(0).to(self.device)
        fmap = F.relu(self._model.features(tensor), inplace=False)
        pooled = F.adaptive_avg_pool2d(fmap, (1, 1)).view(fmap.size(0), -1)
        logits_1 = self._model.classifier(pooled)

        # Horizontal-flip TTA for left/right limb stability
        fmap_flip = F.relu(self._model.features(torch.flip(tensor, dims=[3])), inplace=False)
        pooled_flip = F.adaptive_avg_pool2d(fmap_flip, (1, 1)).view(fmap_flip.size(0), -1)
        logits_2 = self._model.classifier(pooled_flip)

        probs = (0.5 * torch.softmax(logits_1, dim=-1) + 0.5 * torch.softmax(logits_2, dim=-1))[0].detach().cpu().numpy()
        frac_idx = self._classes.index("Fractured") if "Fractured" in self._classes else 1
        frac_prob = float(probs[frac_idx])
        is_fractured = frac_prob >= self._threshold

        scored = [
            {
                "finding": "Fractured" if is_fractured else "No Fracture",
                "probability": round(frac_prob if is_fractured else (1.0 - frac_prob), 4),
                "fracture_probability": round(frac_prob, 4),
                "threshold": round(self._threshold, 3),
                "positive": is_fractured,
            },
            {
                "finding": "No Fracture" if is_fractured else "Fractured",
                "probability": round((1.0 - frac_prob) if is_fractured else frac_prob, 4),
                "fracture_probability": round(frac_prob, 4),
                "threshold": round(self._threshold, 3),
                "positive": not is_fractured,
            },
        ]

        cam_overlay: Image.Image | None = None
        if generate_cam:
            lin = self._model.classifier[-1] if hasattr(self._model.classifier, "__getitem__") else self._model.classifier
            weights = lin.weight[frac_idx]
            cam_map = F.relu((fmap[0] * weights[:, None, None]).sum(dim=0))
            cam_up = F.interpolate(
                cam_map.unsqueeze(0).unsqueeze(0), size=(512, 512), mode="bicubic", align_corners=False
            )[0, 0].detach().cpu().numpy()
            cam_up = np.clip(cam_up, 0.0, None)
            cmax = float(cam_up.max())
            cam_norm = (cam_up / cmax) if cmax > 1e-6 else np.zeros_like(cam_up)

            base_rgb = np.array(disp_pil, dtype=np.float32) / 255.0
            heat_rgb = matplotlib.colormaps["turbo"](cam_norm)[:, :, :3].astype(np.float32)
            alpha = np.clip((cam_norm - 0.22) / 0.78, 0.0, 1.0) * (0.58 if is_fractured else 0.30)
            blended = (1.0 - alpha[:, :, None]) * base_rgb + alpha[:, :, None] * heat_rgb
            cam_overlay = Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))

            draw = ImageDraw.Draw(cam_overlay)
            draw.rectangle([0, 0, 512, 34], fill=(11, 18, 32))
            if is_fractured:
                txt = f"Fracture Grad-CAM: FRACTURED (p={frac_prob:.2f} >= {self._threshold:.2f} | POSITIVE)"
                col = (254, 240, 138)
            else:
                txt = f"Fracture Screen: NO FRACTURE (p_frac={frac_prob:.2f} < {self._threshold:.2f} | NEGATIVE)"
                col = (134, 239, 172)
            draw.text((10, 10), txt, fill=col)

        return scored, cam_overlay


class BiomedCLIPRanker:
    """Lazy-loaded BiomedCLIP encoder for zero-shot slice/patch ranking against clinical queries."""

    MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

    def __init__(self, device: str | None = None) -> None:
        self.device = device or os.getenv("SPECIALIST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is None:
            import open_clip

            model, preprocess = open_clip.create_model_from_pretrained(self.MODEL_ID)
            tokenizer = open_clip.get_tokenizer(self.MODEL_ID)
            model.eval().to(self.device)
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenizer

    @torch.inference_mode()
    def rank_images(
        self,
        images: list[Image.Image],
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """Rank candidate slices/patches by BiomedCLIP similarity to a clinical text query."""
        self._load()
        img_tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in images]).to(self.device)
        text_tokens = self._tokenizer([query]).to(self.device)

        img_feats = self._model.encode_image(img_tensors)
        txt_feats = self._model.encode_text(text_tokens)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)

        sims = (img_feats @ txt_feats.T).squeeze(-1).detach().cpu().tolist()
        ranked = [{"index": i, "score": round(float(s), 4)} for i, s in enumerate(sims)]
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    @torch.inference_mode()
    def score_differentials(
        self,
        image: Image.Image,
        candidate_diagnoses: list[str],
        modality: str = "medical image",
    ) -> list[dict]:
        """Zero-shot BiomedCLIP differential matching for Pathology, MRI, and 2D CT images."""
        self._load()
        cleaned = [d.strip() for d in candidate_diagnoses if d and d.strip()][:6]
        if not cleaned:
            return []
        prompts = [f"{modality} showing {dx}" for dx in cleaned]
        # Add normal control prompt for calibrated contrast
        control_prompt = f"normal healthy {modality} with no abnormality"
        all_prompts = prompts + [control_prompt]

        img_tensor = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        txt_tokens = self._tokenizer(all_prompts).to(self.device)

        img_feat = self._model.encode_image(img_tensor)
        txt_feats = self._model.encode_text(txt_tokens)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)

        logits = (img_feat @ txt_feats.T).squeeze(0)  # cosine similarities
        probs = torch.softmax(logits * 15.0, dim=0).detach().cpu().tolist()
        sims = logits.detach().cpu().tolist()

        labels = cleaned + ["Normal / No Abnormality"]
        scored = [
            {
                "diagnosis": lbl,
                "probability": round(float(p), 4),
                "similarity": round(float(s), 4),
            }
            for lbl, p, s in zip(labels, probs, sims)
        ]
        scored.sort(key=lambda x: x["probability"], reverse=True)
        return scored


def build_temporal_comparison_strip(
    prior_path: str | Path,
    current_path: str | Path,
    prior_date: str,
    current_date: str,
    delta_summary: str = "",
) -> Image.Image:
    """Build a 3-panel longitudinal comparison strip: PRIOR | CURRENT | INTERVAL CHANGE HEATMAP."""
    import matplotlib
    from PIL import ImageDraw

    size = 384
    p_gray = Image.open(prior_path).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    c_gray = Image.open(current_path).convert("L").resize((size, size), Image.Resampling.LANCZOS)

    p_arr = np.array(p_gray, dtype=np.float32)
    c_arr = np.array(c_gray, dtype=np.float32)
    # Z-score normalize intensity so exposure differences don't fake progression
    p_norm = (p_arr - p_arr.mean()) / (p_arr.std() + 1e-5)
    c_norm = (c_arr - c_arr.mean()) / (c_arr.std() + 1e-5)
    diff = np.abs(c_norm - p_norm)
    diff_norm = np.clip((diff - 0.70) / 2.00, 0.0, 1.0)
    # Soft thoracic field vignette so interval map focuses on lung/mediastinum rather than outer body silhouette
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    r2 = ((xx - 0.50) / 0.34) ** 2 + ((yy - 0.48) / 0.36) ** 2
    thoracic_mask = np.clip(1.0 - np.maximum(0.0, r2 - 0.55) / 0.65, 0.0, 1.0)
    diff_norm = diff_norm * thoracic_mask

    base_rgb = np.array(c_gray.convert("RGB"), dtype=np.float32) / 255.0
    heat_rgb = matplotlib.colormaps["inferno"](diff_norm)[:, :, :3].astype(np.float32)
    alpha = diff_norm * 0.62
    diff_img = Image.fromarray(np.clip(((1.0 - alpha[:, :, None]) * base_rgb + alpha[:, :, None] * heat_rgb) * 255.0, 0, 255).astype(np.uint8))

    header_h = 34
    canvas = Image.new("RGB", (size * 3, size + header_h), color=(11, 18, 32))
    draw = ImageDraw.Draw(canvas)
    clean_clauses = [c.strip() for c in delta_summary.split(";") if c.strip()]
    header_deltas = "; ".join(clean_clauses[:2])
    draw.text(
        (10, 10),
        f"Longitudinal Comparison ({prior_date} -> {current_date})  |  {header_deltas}",
        fill=(254, 240, 138),
    )

    panels = [
        (p_gray.convert("RGB"), f"PRIOR ({prior_date})", (148, 163, 184)),
        (c_gray.convert("RGB"), f"CURRENT ({current_date})", (125, 211, 252)),
        (diff_img, "INTERVAL CHANGE MAP", (251, 146, 60)),
    ]
    for idx, (img, label, col) in enumerate(panels):
        ox = idx * size
        canvas.paste(img, (ox, header_h))
        draw.rectangle([ox + 6, header_h + 6, ox + 195, header_h + 26], fill=(11, 18, 32))
        draw.text((ox + 10, header_h + 9), label, fill=col)

    return canvas
