"""Download the open-access Knee X-Ray Osteoporosis Database (Mendeley Data fxjm8fb6mw/2, CC BY 4.0)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw" / "knee_osteoporosis"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MENDELEY_FILES_API = "https://data.mendeley.com/public-api/datasets/fxjm8fb6mw/files"


def _fetch_folder(client: httpx.Client, folder_id: str, out_dir: Path) -> int:
    resp = client.get(MENDELEY_FILES_API, params={"folder_id": folder_id, "version": 2})
    resp.raise_for_status()
    items = resp.json()
    count = 0
    for item in items:
        if item.get("is_folder") or item.get("type") == "folder":
            sub = out_dir / item["name"]
            sub.mkdir(parents=True, exist_ok=True)
            count += _fetch_folder(client, item["id"], sub)
        else:
            dl_url = (item.get("content_details") or {}).get("download_url") or item.get("download_url")
            fname = item.get("filename") or item.get("name") or f"file_{item.get('id')}"
            if not dl_url:
                continue
            dst = out_dir / fname
            if not dst.exists():
                with client.stream("GET", dl_url) as r:
                    r.raise_for_status()
                    with dst.open("wb") as f:
                        for chunk in r.iter_bytes(chunk_size=1024 * 256):
                            f.write(chunk)
            count += 1
    return count


def main() -> None:
    extract_dir = RAW_DIR / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=180.0, headers={"User-Agent": "MedCase-Agent/2.0"}) as client:
        # First try official Mendeley zip endpoint
        zip_path = RAW_DIR / "fxjm8fb6mw-2.zip"
        if not zip_path.exists():
            r_zip = client.get("https://data.mendeley.com/public-api/datasets/fxjm8fb6mw/zip/download", params={"version": 2})
            if r_zip.status_code == 200 and len(r_zip.content) > 10000:
                zip_path.write_bytes(r_zip.content)
                print(f"Downloaded Mendeley ZIP: {len(r_zip.content)/(1024*1024):.2f} MB", flush=True)
        if zip_path.exists() and zip_path.stat().st_size > 10000:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
        else:
            print("Fetching files via Mendeley public API...", flush=True)
            n = _fetch_folder(client, "root", extract_dir)
            print(f"Fetched {n} files via Mendeley public API.", flush=True)

    # Extract any nested zip inside
    for nested in list(extract_dir.rglob("*.zip")):
        target = nested.parent / nested.stem
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(nested, "r") as zf2:
            zf2.extractall(target)
        print(f"Extracted nested zip: {nested.name}", flush=True)

    imgs = [p for p in extract_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
    meta = [p for p in extract_dir.rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls", ".txt"}]
    print(f"Total images found: {len(imgs)}")
    by_parent: dict[str, int] = {}
    for p in imgs:
        key = str(p.parent.relative_to(extract_dir))
        by_parent[key] = by_parent.get(key, 0) + 1
    for k, v in sorted(by_parent.items()):
        print(f"  {k}: {v} images")
    print("Metadata files:", [str(m.relative_to(extract_dir)) for m in meta])


if __name__ == "__main__":
    main()
