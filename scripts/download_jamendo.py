"""
download_jamendo.py - Download MTG-Jamendo dataset from Zenodo.

Run:
    python scripts/download_jamendo.py --output d:/jamendo_data
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from urllib.request import urlopen
import json

import requests
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))
from scripts.config import DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MTG-Jamendo Zenodo Record
# v0.3: metadata + audio TAR archives
# https://mtg.upf.edu/download/whole-song-genre-tagging-with-neural-audio-embeddings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ZENODO_RECORD_ID = "400293"  # MTG-Jamendo with metadata and TARs
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

# File patterns to download:
# - metadata file (small)
# - audio TAR archives (large, ~130GB total)
METADATA_PATTERN = "mtg_jamendo"  # metadata TSV
AUDIO_PATTERN = ".tar.gz"  # audio archives


def fetch_zenodo_files(record_id: str) -> list[dict]:
    """Fetch file list from Zenodo API."""
    log.info(f"Querying Zenodo record {record_id}...")
    try:
        resp = requests.get(ZENODO_API_URL, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # Modern Zenodo API returns files as a list with "key" field
        files = data.get("files", [])
        return files
    except Exception as e:
        log.error(f"Failed to fetch Zenodo files: {e}")
        import traceback
        traceback.print_exc()
        return []


def download_file(url: str, dest: Path, desc: str | None = None) -> bool:
    """Stream download file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        log.info(f"Downloading {desc or dest.name}...")
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 20):  # 1 MiB
                fh.write(chunk)
                bar.update(len(chunk))
        
        log.info(f"✓ Downloaded: {dest}")
        return True
    except Exception as e:
        log.error(f"✗ Download failed: {e}")
        return False


def download_jamendo(output_dir: Path) -> None:
    """Download MTG-Jamendo dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_dir / "metadata"
    audio_dir = output_dir / "audio"
    
    files = fetch_zenodo_files(ZENODO_RECORD_ID)
    
    if not files:
        log.error("No files found on Zenodo. Check internet connection.")
        return
    
    # Separate metadata and audio files
    metadata_files = [f for f in files if "metadata" in f.get("key", "").lower() or "mtgjamendo" in f.get("key", "").lower()]
    audio_files = [f for f in files if ".tar" in f.get("key", "") or ".tar.gz" in f.get("key", "")]
    
    log.info(f"Found {len(metadata_files)} metadata file(s) and {len(audio_files)} audio archive(s)")
    log.info(f"Total files on Zenodo: {len(files)}")
    if len(files) <= 20:
        log.info("Files available:")
        for f in files:
            log.info(f"  - {f.get('key', 'unknown')} ({f.get('size', 0) / 1e9:.2f} GB)")
    
    # Download metadata (small, fast)
    if metadata_files:
        metadata_file = metadata_files[0]
        filename = metadata_file.get("key")
        url = metadata_file.get("links", {}).get("self")
        meta_path = metadata_dir / filename
        if not meta_path.exists():
            download_file(url, meta_path, f"metadata: {filename}")
        else:
            log.info(f"✓ Metadata already exists: {meta_path}")
    
    # Download audio TAR archives (large, slow)
    log.info(f"\nStarting audio archive downloads (~130 GB total)...")
    log.info("This will take several hours. The process is resumable—if interrupted, re-run to continue.")
    
    for i, audio_file in enumerate(audio_files, 1):
        filename = audio_file.get("key")
        url = audio_file.get("links", {}).get("self")
        size_gb = audio_file.get("size", 0) / 1e9
        audio_path = audio_dir / filename
        
        if audio_path.exists():
            log.info(f"[{i}/{len(audio_files)}] ✓ Already exists: {filename}")
            continue
        
        log.info(f"[{i}/{len(audio_files)}] Downloading {filename} ({size_gb:.1f} GB)...")
        download_file(url, audio_path)
    
    log.info(f"\n✓ Download complete!")
    log.info(f"Metadata: {metadata_dir}")
    log.info(f"Audio: {audio_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MTG-Jamendo from Zenodo.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "jamendo",
        help="Output directory for downloaded files.",
    )
    args = parser.parse_args()
    
    download_jamendo(args.output)
