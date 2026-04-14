"""
build_jamendo_splits.py — Stage 1: Parse MTG-Jamendo metadata and build splits.

Reads the raw_30s.tsv metadata file and creates train/val/test split JSON files.

Run:
    python scripts/build_jamendo_splits.py \
        --metadata d:\mtg_melspecs\mtg-repo\data\raw_30s.tsv \
        --mel-dir d:\jamendo_melspecs_from_audio_low \
        --output data/splits_jamendo.json \
        --tag-type genre
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.jamendo_loader import build_splits_from_metadata, save_splits


def main():
    parser = argparse.ArgumentParser(description="Build train/val/test splits from MTG-Jamendo metadata")
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Path to raw_30s.tsv metadata file",
    )
    parser.add_argument(
        "--mel-dir",
        type=Path,
        required=True,
        help="Directory containing extracted mel *.npy shard folders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/splits_jamendo.json"),
        help="Output path for splits JSON",
    )
    parser.add_argument(
        "--tag-type",
        type=str,
        default="genre",
        choices=["genre", "moodtheme", "instrument", "top50"],
        help="Which tags to use for labels",
    )
    parser.add_argument(
        "--min-label-count",
        type=int,
        default=20,
        help="Drop labels that appear fewer than this many times in the available mel set",
    )
    args = parser.parse_args()

    # Create output directory if needed
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Building splits from: {args.metadata}")
    print(f"Mel directory: {args.mel_dir}")
    print(f"Tag type: {args.tag_type}")
    print(f"Min label count: {args.min_label_count}")
    print()

    available_ids = {path.stem for path in args.mel_dir.rglob("*.npy")}
    print(f"Available mel tensors: {len(available_ids)}")

    # Build splits
    splits = build_splits_from_metadata(
        args.metadata,
        available_ids=available_ids,
        tag_type=args.tag_type,
        min_label_count=args.min_label_count,
        random_seed=42,
    )

    # Save splits
    save_splits(splits, args.output)
    print(f"\nSplits saved to {args.output}")


if __name__ == "__main__":
    main()
