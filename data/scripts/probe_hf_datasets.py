"""Fast HTTP probe of ungated Hugging Face medical datasets via the Datasets Server API."""

from __future__ import annotations

import httpx

CANDIDATES = [
    "ykumards/open-i",
    "dz-osamu/IU-Xray",
    "X-iZhang/IU-Xray-RRG",
    "OpenMed/multicare-cases",
    "OpenMed/multicare-images",
    "OpenMed/multicare-case-images",
    "mauro-nievoff/MultiCaRe_Dataset",
    "surajpaib/ReXGroundingCT",
    "flaviagiammarino/vqa-rad",
    "flaviagiammarino/path-vqa",
    "eltorio/ROCOv2-radiology",
]

with httpx.Client(timeout=12.0, follow_redirects=True) as client:
    for repo in CANDIDATES:
        print(f"\n=== {repo} ===", flush=True)
        try:
            meta = client.get(f"https://huggingface.co/api/datasets/{repo}")
            if meta.status_code != 200:
                print(f"  status={meta.status_code}", flush=True)
                continue
            info = meta.json()
            gated = info.get("gated", False)
            print(f"  gated={gated} | downloads={info.get('downloads')}", flush=True)
            if gated:
                continue

            splits_resp = client.get(f"https://datasets-server.huggingface.co/splits?dataset={repo}")
            if splits_resp.status_code != 200:
                print(f"  splits_status={splits_resp.status_code}", flush=True)
                continue
            splits = splits_resp.json().get("splits", [])
            if not splits:
                print("  no parquet splits in viewer", flush=True)
                continue
            s0 = splits[0]
            print(f"  split={s0['config']}/{s0['split']} (total splits={len(splits)})", flush=True)

            rows_resp = client.get(
                "https://datasets-server.huggingface.co/rows",
                params={"dataset": repo, "config": s0["config"], "split": s0["split"], "offset": 0, "length": 1},
            )
            if rows_resp.status_code == 200:
                data = rows_resp.json()
                feats = [(f["name"], f["type"]) for f in data.get("features", [])]
                print(f"  features={feats}", flush=True)
            else:
                print(f"  rows_status={rows_resp.status_code}", flush=True)
        except Exception as exc:
            print(f"  [ERR] {type(exc).__name__}: {exc}", flush=True)
