"""
setup_jamendo.py - Download MTG-Jamendo dataset using official MTG download script.

This script:
1. Clones the MTG-Jamendo repository (contains official download script)
2. Downloads metadata and audio TAR files
3. Validates disk space and suggests appropriate dataset size

Usage:
    python scripts/setup_jamendo.py --output d:/jamendo_data
"""

import subprocess
import sys
from pathlib import Path
import logging
import shutil
import os

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

def run(cmd: list[str], description: str, cwd: Path | None = None) -> bool:
    """Run command and report status."""
    log.info(f"\n▶ {description}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode == 0:
        log.info(f"✓ Success\n")
        return True
    else:
        log.error(f"✗ Failed\n")
        return False

def get_free_space(path: Path) -> float:
    """Get free space in GB for path."""
    import shutil
    total, used, free = shutil.disk_usage(path)
    return free / (1024 ** 3)

def setup_jamendo(output_dir: Path):
    """Download MTG-Jamendo using official MTG script."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    temp_repo = output_dir / "mtg-jamendo-dataset-repo"
    
    log.info("="*70)
    log.info("MTG-Jamendo Setup")
    log.info("="*70)
    
    # Check available space
    free_gb = get_free_space(output_dir)
    log.info(f"\nAvailable disk space: {free_gb:.1f} GB")
    
    # Recommend dataset based on available space
    log.info("\nDataset options:")
    log.info("  - raw_30s/audio:        508 GB (55k tracks, full quality) ← REQUIRES 600GB+")
    log.info("  - raw_30s/audio-low:    156 GB (55k tracks, mono) ← REQUIRES 250GB+")
    log.info("  - autotagging_moodtheme/audio-low: 46 GB (18k tracks, mood/theme)")
    log.info("  - metadata only:        <1 GB (for testing)")
    
    if free_gb < 150:
        log.warning("\n⚠  You have < 150GB free space!")
        log.info("\nRecommendation: Download smaller subset (autotagging_moodtheme/audio-low, 46GB)")
        dataset = "autotagging_moodtheme"
        audio_type = "audio-low"
    elif free_gb < 250:
        log.info("\n✓ You have 150-250GB free. Downloading mood/theme subset (audio-low, 46GB)")
        dataset = "autotagging_moodtheme"
        audio_type = "audio-low"
    else:
        log.info("\n✓ You have 250GB+ free. Downloading full audio (audio-low, 156GB)")
        dataset = "raw_30s"
        audio_type = "audio-low"
    
    log.info(f"→ Selected: {dataset}/{audio_type}")
    
    # Step 1: Clone MTG repository (if not already)
    if temp_repo.exists():
        log.info(f"✓ MTG repository already exists")
    else:
        if not run(
            ["git", "clone", "--depth", "1", "https://github.com/MTG/mtg-jamendo-dataset.git", str(temp_repo)],
            "Cloning MTG-Jamendo repository..."
        ):
            log.error("Failed to clone.")
            return False
    
    # Step 2: Download data using MTG's official script
    download_script = temp_repo / "scripts" / "download" / "download.py"
    
    if not download_script.exists():
        log.error(f"Download script not found at {download_script}")
        return False
    
    log.info(f"\nUsing MTG download script: {download_script}")
    log.info(f"Downloading MTG-Jamendo {dataset}/{audio_type}...")
    log.info("IMPORTANT: This will take MANY hours. Process is resumable.")
    log.info("You can pause (Ctrl+C) and re-run to continue where you left off.\n")
    
    data_output = output_dir / "data"
    
    cmd = [
        sys.executable,
        str(download_script),
        "--dataset", dataset,
        "--type", audio_type,
        "--from", "mtg-fast",  # Use Finnish mirror (faster than Spain)
        str(data_output),
    ]
    
    if not run(cmd, f"Downloading {dataset}/{audio_type} from MTG mirror...", cwd=temp_repo):
        log.error("Download failed!")
        log.info("Re-run this script to resume the download.")
        return False
    
    # Success
    if data_output.exists():
        log.info(f"✓ Dataset downloaded to {data_output}")
        return True
    else:
        log.error("Download succeeded but output directory not found!")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download MTG-Jamendo dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("d:") / "jamendo_data",
        help="Output directory for Jamendo data",
    )
    args = parser.parse_args()
    
    success = setup_jamendo(args.output)
    sys.exit(0 if success else 1)
