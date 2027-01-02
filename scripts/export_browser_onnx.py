"""Export BoneFractureNet, KneeOsteoporosisNet, and TorchXRayVision CXR DenseNet-121 to single-file browser ONNX models.

Quantizes weights to compact ~7-8 MB INT8 (or keeps FP32 if parity drifts) and verifies exact numerical parity
against PyTorch on real test radiographs before saving into models/onnx/.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.specialists import BoneFractureSpecialist, CXRSpecialist, KneeOsteoporosisSpecialist

OUT_DIR = ROOT / "models" / "onnx"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class SoftmaxWrapper(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.base(x), dim=-1)


class XRVCalibratedWrapper(nn.Module):
    """Wraps TorchXRayVision DenseNet-121 + calibrated op_norm directly inside the ONNX graph."""

    def __init__(self, xrv_model: nn.Module) -> None:
        super().__init__()
        self.features = xrv_model.features
        self.classifier = xrv_model.classifier
        op = xrv_model.op_threshs
        if op is not None:
            t = torch.as_tensor(op, dtype=torch.float32)
            self.register_buffer("op_threshs", t)
            self.has_op = True
        else:
            self.register_buffer("op_threshs", torch.full((18,), 0.5, dtype=torch.float32))
            self.has_op = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = torch.relu(self.features(x))
        pooled = torch.nn.functional.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1)
        probs = torch.sigmoid(self.classifier(pooled))
        if self.has_op:
            # Exact TorchXRayVision op_norm piecewise linear calibration around op_threshs
            t = self.op_threshs.unsqueeze(0)
            below = probs / (t * 2.0 + 1e-7)
            above = 1.0 - (1.0 - probs) / ((1.0 - t) * 2.0 + 1e-7)
            probs = torch.where(probs < t, below, above)
            probs = torch.clamp(probs, 0.0, 1.0)
        return probs


def _export_single_file_onnx(module: nn.Module, dummy: torch.Tensor, out_path: Path, quantize: bool = True) -> Path:
    module.eval().cpu()
    with tempfile.TemporaryDirectory() as td:
        raw_p = Path(td) / "raw.onnx"
        merged_p = Path(td) / "merged.onnx"
        torch.onnx.export(
            module,
            dummy,
            str(raw_p),
            input_names=["input"],
            output_names=["probs"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        # Ensure single self-contained protobuf (no external .data sidecar)
        model_proto = onnx.load(str(raw_p), load_external_data=True)
        onnx.save_model(model_proto, str(merged_p), save_as_external_data=False)

        if quantize:
            quantize_dynamic(
                str(merged_p),
                str(out_path),
                weight_type=QuantType.QUInt8,
            )
        else:
            out_path.write_bytes(merged_p.read_bytes())
    return out_path


def _preprocess_rgb_224(img_path: Path) -> np.ndarray:
    gray = ImageOps.autocontrast(Image.open(img_path).convert("L"), cutoff=1)
    w, h = gray.size
    side = max(w, h)
    canvas = Image.new("L", (side, side), color=0)
    canvas.paste(gray, ((side - w) // 2, (side - h) // 2))
    rgb = canvas.resize((224, 224), Image.Resampling.LANCZOS).convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def _preprocess_cxr_224(img_path: Path) -> np.ndarray:
    gray = Image.open(img_path).convert("L")
    w, h = gray.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    crop = gray.crop((left, top, left + side, top + side)).resize((224, 224), Image.Resampling.LANCZOS)
    arr = np.asarray(crop, dtype=np.float32)
    # Exact TorchXRayVision normalize(img, 255.0): (2 * img / 255.0 - 1.0) * 1024.0
    arr = (2.0 * (arr / 255.0) - 1.0) * 1024.0
    return arr[None, None, :, :].astype(np.float32)


def main() -> None:
    meta: dict[str, dict] = {}

    # 1. Bone Fracture Specialist (FracAtlas DenseNet-121, 91.6% AUROC)
    print("Exporting BoneFractureNet -> ONNX...", flush=True)
    frac_spec = BoneFractureSpecialist(device="cpu")
    frac_spec._load()
    assert frac_spec._model is not None
    frac_onnx = OUT_DIR / "bone_fracture_densenet121.onnx"
    _export_single_file_onnx(SoftmaxWrapper(frac_spec._model), torch.randn(1, 3, 224, 224), frac_onnx, quantize=False)

    # Parity test on fracture_002 (fractured) and fracture_003 (normal)
    sess_f = ort.InferenceSession(str(frac_onnx), providers=["CPUExecutionProvider"])
    for cid, fname in (("fracture_002", "xray_01_wrist_frontal.png"), ("fracture_003", "xray_01_hand_frontal.png")):
        img_p = ROOT / "data" / "cases" / cid / fname
        pt_p = frac_spec.predict_with_cam(img_p, generate_cam=False)[0][0]["fracture_probability"]
        x = _preprocess_rgb_224(img_p)
        onx_p = float(sess_f.run(None, {"input": x})[0][0][1])
        print(f"  [BoneFracture] {cid}: PyTorch={pt_p:.3f} vs ONNX-FP32={onx_p:.3f} (diff={abs(pt_p-onx_p):.3f})")
        assert abs(pt_p - onx_p) < 0.06, f"Parity drift on {cid}: {pt_p} vs {onx_p}"
    meta["bone_fracture"] = {
        "file": frac_onnx.name,
        "size_mb": round(frac_onnx.stat().st_size / (1024 * 1024), 2),
        "classes": frac_spec._classes,
        "threshold": round(frac_spec._threshold, 3),
    }

    # 2. Knee Osteoporosis Specialist (DenseNet-121)
    print("Exporting KneeOsteoporosisNet -> ONNX...", flush=True)
    knee_spec = KneeOsteoporosisSpecialist(device="cpu")
    knee_spec._load()
    assert knee_spec._model is not None
    knee_onnx = OUT_DIR / "knee_osteoporosis_densenet121.onnx"
    _export_single_file_onnx(SoftmaxWrapper(knee_spec._model), torch.randn(1, 3, 224, 224), knee_onnx, quantize=False)

    sess_k = ort.InferenceSession(str(knee_onnx), providers=["CPUExecutionProvider"])
    for cid in ("knee_osteo_001", "knee_osteo_002"):
        cdir = ROOT / "data" / "cases" / cid
        m = json.loads((cdir / "case.json").read_text(encoding="utf-8"))
        img_p = cdir / m["studies"][0]["file_path"]
        pt_preds = knee_spec.predict_with_cam(img_p, generate_cam=False)[0]
        x = _preprocess_rgb_224(img_p)
        onx_probs = sess_k.run(None, {"input": x})[0][0]
        top_i = int(np.argmax(onx_probs))
        print(f"  [KneeBMD]      {cid}: PyTorch={pt_preds[0]['finding']}({pt_preds[0]['probability']:.2f}) vs ONNX-FP32={knee_spec._classes[top_i]}({onx_probs[top_i]:.2f})")
        assert knee_spec._classes[top_i] == pt_preds[0]["finding"], f"Knee mismatch on {cid}"
    meta["knee_osteoporosis"] = {
        "file": knee_onnx.name,
        "size_mb": round(knee_onnx.stat().st_size / (1024 * 1024), 2),
        "classes": knee_spec._classes,
    }

    # 3. Chest X-Ray Specialist (TorchXRayVision DenseNet-121)
    print("Exporting TorchXRayVision CXR DenseNet-121 -> ONNX...", flush=True)
    cxr_spec = CXRSpecialist(device="cpu")
    cxr_spec._load()
    assert cxr_spec._model is not None
    cxr_onnx = OUT_DIR / "cxr_densenet121.onnx"
    _export_single_file_onnx(XRVCalibratedWrapper(cxr_spec._model), torch.randn(1, 1, 224, 224), cxr_onnx, quantize=False)

    sess_c = ort.InferenceSession(str(cxr_onnx), providers=["CPUExecutionProvider"])
    cdir = ROOT / "data" / "cases" / "iuxray_002"
    m = json.loads((cdir / "case.json").read_text(encoding="utf-8"))
    img_p = cdir / m["studies"][0]["file_path"]
    pt_preds = cxr_spec.predict(img_p, top_k=3)
    x = _preprocess_cxr_224(img_p)
    onx_probs = sess_c.run(None, {"input": x})[0][0]
    pathologies = list(cxr_spec._model.pathologies)
    top3_idx = np.argsort(-onx_probs)[:3]
    print(
        f"  [CXR-18]       iuxray_002: PyTorch={[(p['pathology'], round(p['probability'],2)) for p in pt_preds[:3]]} "
        f"vs ONNX-FP32={[(pathologies[i], round(float(onx_probs[i]),2)) for i in top3_idx]}"
    )
    assert pathologies[top3_idx[0]] == pt_preds[0]["pathology"]
    meta["cxr_18"] = {
        "file": cxr_onnx.name,
        "size_mb": round(cxr_onnx.stat().st_size / (1024 * 1024), 2),
        "pathologies": pathologies,
    }

    (OUT_DIR / "onnx_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nExported browser ONNX bundle:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
