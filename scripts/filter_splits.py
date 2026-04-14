"""
Filter splits to only include tracks available in downloaded TAR files.

This fixes the "Track not found in TAR index" errors by removing track IDs
that don't exist in the 70 available TAR files.
"""

import logging
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import DATA_DIR, MTG_TAR_DIR, SPLITS_FILE_JAMENDO
from scripts.jamendo_loader import (
    TAR_StreamDataset,
    load_splits,
    save_splits,
)

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def filter_splits_for_available_tracks():
    """Load splits and filter to only tracks in current TAR files"""
    
    log.info(f"Loading splits from {SPLITS_FILE_JAMENDO}...")
    splits = load_splits(SPLITS_FILE_JAMENDO)
    
    original_totals = {
        'train': len(splits['train']),
        'val': len(splits['val']),
        'test': len(splits['test']),
    }
    
    log.info(f"Original split sizes: train={original_totals['train']}, val={original_totals['val']}, test={original_totals['test']}")
    
    # Create a dummy TAR dataset to index available tracks (this is fast, just scans TAR headers)
    log.info("Indexing available tracks in TAR files...")
    tar_ds = TAR_StreamDataset(
        tar_dir=MTG_TAR_DIR,
        track_ids=[],
        labels=[],
        n_classes=97,
        batch_size=1,
    )
    
    available_track_ids = set(tar_ds.tar_index.keys())
    log.info(f"Found {len(available_track_ids)} available tracks in TAR files")
    
    # Filter each split
    filtered_splits = {}
    for split_name in ['train', 'val', 'test']:
        original_ids = list(splits[split_name].keys())
        filtered_ids = [tid for tid in original_ids if tid in available_track_ids]
        filtered_splits[split_name] = {tid: splits[split_name][tid] for tid in filtered_ids}
        
        removed = original_totals[split_name] - len(filtered_ids)
        pct = (100 * len(filtered_ids) / original_totals[split_name]) if original_totals[split_name] > 0 else 0
        log.info(f"{split_name.upper()}: {len(filtered_ids)}/{original_totals[split_name]} available ({pct:.1f}%, removed {removed} missing)")
    
    filtered_splits['label_names'] = splits['label_names']
    
    # Save filtered splits
    log.info(f"Saving filtered splits to {SPLITS_FILE_JAMENDO}...")
    save_splits(filtered_splits, SPLITS_FILE_JAMENDO)
    
    total = sum(len(filtered_splits[s]) for s in ['train', 'val', 'test'])
    log.info(f"✓ Done! New total: {total} samples (was {sum(original_totals.values())})")
    log.info(f"  Train: {len(filtered_splits['train'])}, Val: {len(filtered_splits['val'])}, Test: {len(filtered_splits['test'])}")


if __name__ == "__main__":
    filter_splits_for_available_tracks()
