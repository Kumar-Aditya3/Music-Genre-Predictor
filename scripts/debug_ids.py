"""Debug script to check track ID format and matching"""

from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.jamendo_loader import load_splits, TAR_StreamDataset

# Load splits
splits_path = Path("d:/projects/Music-Genre-Classifier/data/splits_jamendo.json")
splits = load_splits(splits_path)

print("Sample track IDs from SPLITS:")
train_ids = list(splits['train'].keys())[:5]
for tid in train_ids:
    print(f"  {tid}")

# Build TAR index
tar_dataset = TAR_StreamDataset(
    tar_dir=Path("d:/mtg_melspecs/data"),
    track_ids=[],
    labels=[],
    n_classes=97,
    batch_size=1,
)

print("\nSample track IDs from TAR files:")
tar_ids = list(tar_dataset.tar_index.keys())[:5]
for tid in tar_ids:
    print(f"  {tid}")

print("\nChecking if sample split track exists in TAR:")
for tid in train_ids[:3]:
    exists = tid in tar_dataset.tar_index
    print(f"  {tid}: {exists}")

print("\n\nFull stats:")
print(f"Total track IDs in splits: {sum(len(splits[s]) for s in ['train', 'val', 'test'])}")
print(f"Total track IDs in TAR index: {len(tar_dataset.tar_index)}")
print(f"Tracks in splits that are in TAR: {len(set(train_ids) & set(tar_dataset.tar_index.keys()))}")
