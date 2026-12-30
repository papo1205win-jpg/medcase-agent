"""One-command uploader to deploy the Track (9) Workstation to a free public Hugging Face Space.

Usage:
    python scripts/deploy_hf_space.py --repo-id <your-hf-username>/track9-medical-diagnostic-agent

Prerequisites:
    Run `hf auth login` (or set HF_TOKEN env var with a Write token from https://huggingface.co/settings/tokens).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

SPACE_README_HEADER = """---
title: Track 9 Multi-Modal Medical Diagnostic Agent
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: 3.11
app_file: app.py
pinned: false
short_description: Multi-modal, multi-view & 3D anatomy clinical diagnostic agent
---

"""

INCLUDE_FILES = [
    "app.py",
    "requirements.txt",
]

INCLUDE_DIRS = [
    "agent",
    "assets",
    "data/cases",
    "demo",
    "eval",
    "models",
    "tools",
]

INCLUDE_OUTPUTS = [
    "outputs/ablation_summary.md",
    "outputs/ablation_by_modality.md",
    "outputs/per_case_results.csv",
]

SKIP_EXTENSIONS = {".nii", ".gz", ".dcm", ".pyc"}
SKIP_DIR_NAMES = {"__pycache__", ".git", ".venv", ".gradio", "exported_reports"}


def stage_clean_space_bundle(stage_dir: Path) -> int:
    """Copy only lightweight, de-identified Space-ready files (no raw >100MB NIfTIs, no .env)."""
    count = 0
    for rel in INCLUDE_FILES + INCLUDE_OUTPUTS:
        src = ROOT / rel
        if src.exists():
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            count += 1

    for rel_dir in INCLUDE_DIRS:
        src_root = ROOT / rel_dir
        if not src_root.exists():
            continue
        for src in src_root.rglob("*"):
            if src.is_dir():
                continue
            if any(part in SKIP_DIR_NAMES for part in src.parts):
                continue
            if src.suffix.lower() in SKIP_EXTENSIONS:
                continue
            rel = src.relative_to(ROOT)
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            count += 1

    # Write Space-formatted README.md (YAML frontmatter + project README body)
    orig_readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    if orig_readme.startswith("---\n"):
        parts = orig_readme.split("---\n", 2)
        orig_readme = parts[2] if len(parts) == 3 else orig_readme
    (stage_dir / "README.md").write_text(SPACE_README_HEADER + orig_readme.lstrip(), encoding="utf-8")
    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Track (9) Workstation to Hugging Face Spaces.")
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF Space repo ID, e.g. your-username/track9-medical-diagnostic-agent",
    )
    parser.add_argument("--private", action="store_true", help="Create a private Space instead of public.")
    args = parser.parse_args()

    api = HfApi()
    try:
        who = api.whoami()
        print(f"Authenticated on Hugging Face as: {who.get('name')}", flush=True)
    except Exception as exc:
        print(
            "ERROR: Not logged into Hugging Face.\n"
            "Run:  .venv\\Scripts\\hf.exe auth login   (or set HF_TOKEN env var with a Write token)\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    stage_dir = Path(tempfile.mkdtemp(prefix="hf_space_stage_"))
    try:
        n_files = stage_clean_space_bundle(stage_dir)
        total_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"Staged {n_files} clean files ({total_mb:.2f} MB) in {stage_dir}", flush=True)

        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )
        print(f"Space ready: https://huggingface.co/spaces/{args.repo_id}", flush=True)
        print("Uploading bundle to Hugging Face Spaces (this takes ~15-40s)...", flush=True)
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy Track 9 Multi-Modal Medical Diagnostic Workstation (27 cases + 3D + Privacy Guard)",
        )
        print(f"\nDEPLOYED! Public URL: https://huggingface.co/spaces/{args.repo_id}", flush=True)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
