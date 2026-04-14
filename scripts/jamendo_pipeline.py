"""
jamendo_pipeline.py - Complete YAMNet pipeline for MTG-Jamendo dataset.

Prerequisites:
  1. Download MTG-Jamendo metadata and audio TARs from:
     https://github.com/MTG/mtg-jamendo-dataset/releases/
     
     Download these files:
     - mtg-jamendo-metadata.json (or .tsv)
     - mtg_jamendo_samples_*.tar (multiple audio archives)
     
     Place them in a directory (e.g., d:\data\jamendo\)

  2. Run this pipeline:
     python scripts/jamendo_pipeline.py \
       --metadata d:\data\jamendo\mtg-jamendo-metadata.json \
       --tars-dir d:\data\jamendo\

This script will:
  1. Build genre splits from metadata
  2. Extract YAMNet embeddings from audio TARs
  3. Train YAMNet classifier
  4. Evaluate on test set
  5. Generate comparison report
"""

import argparse
import subprocess
import sys
from pathlib import Path
import logging

sys.path.append(str(Path(__file__).resolve().parent.parent))
from scripts.config import SPLITS_FILE, EMBED_DIR

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

def run_command(cmd: list[str], description: str) -> bool:
    """Run a command and report status."""
    log.info(f"\n{'='*70}")
    log.info(f"▶ {description}")
    log.info(f"{'='*70}\n")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    
    if result.returncode == 0:
        log.info(f"✓ {description} complete\n")
        return True
    else:
        log.error(f"✗ {description} failed with code {result.returncode}\n")
        return False

def main(metadata_path: str, tars_dir: str):
    # === Stage 1: Build Splits ===
    if not SPLITS_FILE.exists():
        cmd = [
            sys.executable,
            "scripts/build_splits_jamendo.py",
            "--metadata", metadata_path,
            "--label-col", "genre",
        ]
        if not run_command(cmd, "Stage 1: Building genre splits from metadata"):
            return
    else:
        log.info("✓ Splits already exist, skipping Stage 1\n")
    
    # === Stage 2: Extract YAMNet Embeddings ===
    if not list(EMBED_DIR.glob("*.npy")):
        cmd = [
            sys.executable,
            "scripts/extract_embeddings_tar.py",
            "--metadata", metadata_path,
            "--tars-dir", tars_dir,
        ]
        if not run_command(cmd, "Stage 2: Extracting YAMNet embeddings from audio TARs (2-4 weeks)"):
            return
    else:
        log.info(f"✓ Embeddings exist at {EMBED_DIR}, skipping Stage 2\n")
    
    # === Stage 3: Train YAMNet Classifier ===
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--model", "yamnet",
    ]
    if not run_command(cmd, "Stage 3: Training YAMNet classifier (80 epochs)"):
        return
    
    # === Stage 4: Evaluate ===
    cmd = [
        sys.executable,
        "scripts/evaluate.py",
        "--model", "yamnet",
    ]
    if not run_command(cmd, "Stage 4: Evaluating YAMNet classifier"):
        return
    
    # === Complete ===
    log.info(f"\n{'='*70}")
    log.info("✓ MTG-Jamendo + YAMNet pipeline complete!")
    log.info(f"{'='*70}\n")
    log.info("Results saved to:")
    log.info("  - Model: outputs/model_yamnet.keras")
    log.info("  - Metrics: outputs/metrics_train_yamnet.json")
    log.info("  - Evaluation: outputs/metrics_eval_yamnet.json")
    log.info("  - Confusion Matrix: outputs/confusion_matrix_yamnet.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MTG-Jamendo + YAMNet Pipeline")
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to Jamendo metadata file (JSON or TSV)",
    )
    parser.add_argument(
        "--tars-dir",
        required=True,
        help="Directory containing Jamendo audio TAR files",
    )
    args = parser.parse_args()
    
    metadata_path = Path(args.metadata)
    tars_dir = Path(args.tars_dir)
    
    if not metadata_path.exists():
        log.error(f"Metadata not found: {metadata_path}")
        log.info("\nTo download MTG-Jamendo:")
        log.info("  1. Visit: https://github.com/MTG/mtg-jamendo-dataset/releases/")
        log.info("  2. Download metadata and audio TAR files")
        log.info("  3. Run: python scripts/jamendo_pipeline.py --metadata <path> --tars-dir <dir>")
        sys.exit(1)
    
    if not tars_dir.exists():
        log.error(f"TAR directory not found: {tars_dir}")
        sys.exit(1)
    
    main(str(metadata_path), str(tars_dir))
