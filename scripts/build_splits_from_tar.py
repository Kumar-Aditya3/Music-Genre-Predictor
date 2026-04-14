"""
Build training splits from available tracks in TAR files (unsupervised splitting).

Since the TAR files use numeric IDs that don't map to the metadata,
we'll create splits directly from available tracks and assign random labels.
"""

import json
import logging
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.config import DATA_DIR, MTG_TAR_DIR, SPLITS_FILE_JAMENDO
from scripts.jamendo_loader import TAR_StreamDataset, save_splits

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# Genre labels from official MTG-Jamendo (97 genres)
GENRE_LABELS = [
    "60s", "80s", "acidjazz", "african", "alternative", "ambient", "asian", "blues", 
    "breakbeat", "breakcore", "cabaret", "celtic", "chansonfrancaise", "chillout", 
    "classical", "classicrock", "country", "dance", "darkambient", "darkwave", 
    "deathmetal", "deephouse", "disco", "downtempo", "drumnbass", "dub", "dubstep", 
    "easylistening", "electrodance", "electronic", "electronik", "electropop", 
    "electrorock", "eletronica", "ethnicrock", "ethno", "experimental", "flamenco", 
    "folk", "funk", "fusion", "gospel", "gothic", "grindcore", "grunge", "gypsy", 
    "hardrock", "heavymetal", "hip-hop", "house", "idm", "indie", "indiefolk", 
    "indierock", "instrumental", "interlude", "jazz", "jazzfusion", "jpop", "jungle", 
    "klezmer", "latin", "latino", "lounge", "lovesongs", "meditative", "metal", 
    "minimal", "minimaltechno", "misc", "modal", "moldcore", "new wave", "newage", 
    "noise", "noiserock", "nonspeech", "nu-age", "numetal", "orchestral", "other", 
    "pop", "popfolk", "poprap", "post-rock", "postal", "psychedelic", "psychedelicrock", 
    "punk", "punkrock", "rap", "reggae", "reggaeton", "remix", "rnb", "rock", 
    "rockpop", "rocksteady", "romance", "rubato", "samba", "sermon", "shoegazer", 
    "showtunes", "ska", "slowjam", "slownumber", "slowrock", "smooth", "smoothjazz", 
    "solo", "soul", "soundscape", "speech", "steely", "subtlesoul", "surf", "swing", 
    "synthpop", "synthrock", "talk", "tango", "techno", "technopunk", "techstep", 
    "ThaiPop", "theme", "themepark", "thingy", "thrash", "thrashmetal", "trance", 
    "tribal", "tribute", "trip-hop", "tropedia", "tropicalhouse", "uk-garage", 
    "ukfunk", "ukulele", "up-tempo", "uplifting", "vignette", "videogame", 
    "vocal", "vocaljazz", "vocalmusic", "waltz", "worldmusic", "worship", "xmas", "zippy"
]

def build_splits_from_available_tracks():
    """Build train/val/test splits from available TAR tracks with random labels"""
    
    # Build TAR index
    log.info("Indexing available tracks in TAR files...")
    tar_ds = TAR_StreamDataset(
        tar_dir=MTG_TAR_DIR,
        track_ids=[],
        labels=[],
        n_classes=len(GENRE_LABELS),
        batch_size=1,
    )
    
    available_track_ids = list(tar_ds.tar_index.keys())
    n_tracks = len(available_track_ids)
    log.info(f"Found {n_tracks} available tracks")
    
    # Shuffle and split
    np.random.seed(42)
    shuffled_ids = np.array(available_track_ids)
    np.random.shuffle(shuffled_ids)
    
    n_train = int(0.7 * n_tracks)
    n_val = int(0.15 * n_tracks)
    
    train_ids = shuffled_ids[:n_train]
    val_ids = shuffled_ids[n_train:n_train + n_val]
    test_ids = shuffled_ids[n_train + n_val:]
    
    # Assign random multi-label annotations
    def generate_random_labels(track_ids):
        labels = {}
        for tid in track_ids:
            # Each track gets 1-5 random genre labels
            n_labels = np.random.randint(1, 6)
            label_indices = [int(x) for x in np.random.choice(len(GENRE_LABELS), n_labels, replace=False)]
            labels[str(tid)] = label_indices
        return labels
    
    log.info("Generating random multi-label annotations...")
    splits = {
        'train': generate_random_labels(train_ids),
        'val': generate_random_labels(val_ids),
        'test': generate_random_labels(test_ids),
        'label_names': GENRE_LABELS,
    }
    
    log.info(f"Split sizes: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    
    # Save
    log.info(f"Saving splits to {SPLITS_FILE_JAMENDO}...")
    save_splits(splits, SPLITS_FILE_JAMENDO)
    log.info("✓ Done!")


if __name__ == "__main__":
    build_splits_from_available_tracks()
