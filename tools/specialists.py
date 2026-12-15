"""Lightweight medical specialist vision tools (TorchXRayVision + BiomedCLIP)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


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

            # Clean clinical header banner
            draw = ImageDraw.Draw(cam_overlay)
            draw.rectangle([0, 0, 512, 34], fill=(11, 18, 32))
            status = "POSITIVE" if top_entry["probability"] >= 0.50 else "LOW / SCREEN"
            draw.text(
                (10, 10),
                f"Grad-CAM Saliency: {top_entry['pathology']} (p={top_entry['probability']:.2f} | {status})",
                fill=(254, 240, 138) if top_entry["probability"] >= 0.50 else (148, 163, 184),
            )

        return clean_scored, cam_overlay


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
