"""
config.py — Single source of truth for all paths and hyperparameters.

Import this module in every other script instead of hardcoding values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR       = Path(__file__).resolve().parent.parent  # project root

DATA_DIR       = ROOT_DIR / "data"
# Audio zip was extracted into data/fma_large/ (single-nested)
FMA_AUDIO_DIR  = DATA_DIR / "fma_large"
# Metadata zip was extracted into data/fma_metadata/ (single-nested)
FMA_META_DIR   = DATA_DIR / "fma_metadata"
PROCESSED_DIR  = DATA_DIR / "processed"
SPLITS_FILE    = DATA_DIR / "splits.json"
SKIP_LIST_FILE = DATA_DIR / "skip_list.txt"

# MTG-Jamendo mel-spectrograms
MTG_TAR_DIR    = Path("d:/mtg_melspecs/data")  # Raw TAR files
MTG_EXTRACTED_DIR = Path("d:/mtg_melspecs/extracted_raw_30s_melspecs")
MTG_AUDIOLOW_MEL_DIR = Path("d:/jamendo_melspecs_from_audio_low")
MTG_METADATA   = Path("d:/mtg_melspecs/mtg-repo/data/raw_30s.tsv")
SPLITS_FILE_JAMENDO = DATA_DIR / "splits_jamendo.json"

OUTPUTS_DIR    = ROOT_DIR / "outputs"
MODEL_PATH     = OUTPUTS_DIR / "model.keras"
MODEL_PATH_MNET = OUTPUTS_DIR / "model_mobilenetv2.keras"
MODEL_PATH_CNN  = OUTPUTS_DIR / "model_custom_cnn.keras"
MODEL_PATH_MUSICNN = OUTPUTS_DIR / "model_musicnn.keras"
MODEL_PATH_TRANS = OUTPUTS_DIR / "model_transformer.keras"
MODEL_PATH_YAMNET = OUTPUTS_DIR / "model_yamnet.keras"
MODEL_PATH_CONVNEXT = OUTPUTS_DIR / "model_convnext.keras"
MODEL_PATH_SPECTROTEMP = OUTPUTS_DIR / "model_spectrotemporal.keras"
THRESHOLDS_PATH_CONVNEXT = OUTPUTS_DIR / "thresholds_convnext.json"
THRESHOLDS_PATH_MNET = OUTPUTS_DIR / "thresholds_mobilenetv2.json"
THRESHOLDS_PATH_CNN = OUTPUTS_DIR / "thresholds_custom_cnn.json"
THRESHOLDS_PATH_MUSICNN = OUTPUTS_DIR / "thresholds_musicnn.json"
THRESHOLDS_PATH_TRANS = OUTPUTS_DIR / "thresholds_transformer.json"
THRESHOLDS_PATH_SPECTROTEMP = OUTPUTS_DIR / "thresholds_spectrotemporal.json"
CONFUSION_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CONFUSION_PATH_MNET = OUTPUTS_DIR / "confusion_matrix_mobilenetv2.png"
CONFUSION_PATH_CNN  = OUTPUTS_DIR / "confusion_matrix_custom_cnn.png"
CONFUSION_PATH_TRANS = OUTPUTS_DIR / "confusion_matrix_transformer.png"
CONFUSION_PATH_YAMNET = OUTPUTS_DIR / "confusion_matrix_yamnet.png"

LOG_DIR        = OUTPUTS_DIR / "logs"
DOWNLOAD_LOG   = LOG_DIR / "download.log"
EXTRACT_LOG    = LOG_DIR / "extract.log"
AUGMENT_LOG    = LOG_DIR / "augment.log"
TRAIN_LOG      = LOG_DIR / "train.log"
TRAIN_HISTORY  = LOG_DIR / "train_history.csv"
TRAIN_LOG_MNET     = LOG_DIR / "train_mobilenetv2.log"
TRAIN_LOG_CNN      = LOG_DIR / "train_custom_cnn.log"
TRAIN_LOG_MUSICNN  = LOG_DIR / "train_musicnn.log"
TRAIN_LOG_TRANS    = LOG_DIR / "train_transformer.log"
TRAIN_LOG_YAMNET   = LOG_DIR / "train_yamnet.log"
TRAIN_LOG_CONVNEXT = LOG_DIR / "train_convnext.log"
TRAIN_LOG_SPECTROTEMP = LOG_DIR / "train_spectrotemporal.log"
TRAIN_HISTORY_MNET = LOG_DIR / "train_history_mobilenetv2.csv"
TRAIN_HISTORY_CNN  = LOG_DIR / "train_history_custom_cnn.csv"
TRAIN_HISTORY_MUSICNN = LOG_DIR / "train_history_musicnn.csv"
TRAIN_HISTORY_TRANS = LOG_DIR / "train_history_transformer.csv"
TRAIN_HISTORY_YAMNET = LOG_DIR / "train_history_yamnet.csv"
TRAIN_HISTORY_CONVNEXT = LOG_DIR / "train_history_convnext.csv"
TRAIN_HISTORY_SPECTROTEMP = LOG_DIR / "train_history_spectrotemporal.csv"
EVAL_LOG       = LOG_DIR / "evaluate.log"
EVAL_LOG_MNET  = LOG_DIR / "evaluate_mobilenetv2.log"
EVAL_LOG_CNN   = LOG_DIR / "evaluate_custom_cnn.log"
EVAL_LOG_TRANS = LOG_DIR / "evaluate_transformer.log"
EVAL_LOG_YAMNET = LOG_DIR / "evaluate_yamnet.log"
EVAL_LOG_CONVNEXT = LOG_DIR / "evaluate_convnext.log"

METRICS_TRAIN_MNET = OUTPUTS_DIR / "metrics_train_mobilenetv2.json"
METRICS_TRAIN_CNN  = OUTPUTS_DIR / "metrics_train_custom_cnn.json"
METRICS_TRAIN_MUSICNN = OUTPUTS_DIR / "metrics_train_musicnn.json"
METRICS_TRAIN_TRANS = OUTPUTS_DIR / "metrics_train_transformer.json"
METRICS_TRAIN_YAMNET = OUTPUTS_DIR / "metrics_train_yamnet.json"
METRICS_TRAIN_CONVNEXT = OUTPUTS_DIR / "metrics_train_convnext.json"
METRICS_TRAIN_SPECTROTEMP = OUTPUTS_DIR / "metrics_train_spectrotemporal.json"
METRICS_EVAL_MNET  = OUTPUTS_DIR / "metrics_eval_mobilenetv2.json"
METRICS_EVAL_CNN   = OUTPUTS_DIR / "metrics_eval_custom_cnn.json"
METRICS_EVAL_MUSICNN = OUTPUTS_DIR / "metrics_eval_musicnn.json"
METRICS_EVAL_TRANS = OUTPUTS_DIR / "metrics_eval_transformer.json"
METRICS_EVAL_YAMNET = OUTPUTS_DIR / "metrics_eval_yamnet.json"
METRICS_EVAL_CONVNEXT = OUTPUTS_DIR / "metrics_eval_convnext.json"
METRICS_EVAL_SPECTROTEMP = OUTPUTS_DIR / "metrics_eval_spectrotemporal.json"

COMPARE_CSV = OUTPUTS_DIR / "comparison.csv"
COMPARE_MD  = OUTPUTS_DIR / "comparison.md"

# ---------------------------------------------------------------------------
# Download URLs  (official FMA GitHub release)
# ---------------------------------------------------------------------------
FMA_AUDIO_URL = (
    "https://os.unil.cloud.switch.ch/fma/fma_large.zip"
)
FMA_META_URL = (
    "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
)

# ---------------------------------------------------------------------------
# Audio / Feature-Extraction Hyperparameters
# ---------------------------------------------------------------------------
SAMPLE_RATE  = 22_050      # Hz — librosa default; good for music
DURATION     = 30.0        # seconds per clip (FMA clips are exactly 30s)
N_FFT        = 2048        # FFT window size
HOP_LENGTH   = 512         # samples between frames
N_MELS       = 128         # mel filterbank bins
IMG_SIZE     = 224         # resize spectrogram to 224×224 for MobileNetV2

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
AUG_TIME_RATES   = [0.9, 1.1]   # speed multipliers (time-stretch)
AUG_PITCH_STEPS  = [-2, 2]      # semitones (pitch-shift)
AUG_NOISE_STD    = 0.005        # Gaussian noise standard deviation

# ---------------------------------------------------------------------------
# Data Split
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE      = 32         # Increased from 16 for 600k samples (faster convergence)
PHASE1_EPOCHS   = 18         # longer warm-up to improve head convergence
PHASE2_EPOCHS   = 45         # fine-tune
PHASE1_LR       = 3e-4
PHASE2_LR       = 1e-5
UNFREEZE_LAYERS = 60         # unfreeze more layers for better adaptation
DROPOUT_1       = 0.5        # stronger regularization
DROPOUT_2       = 0.5        # stronger regularization
DENSE_1         = 256        # fewer parameters to prevent memorization
DENSE_2         = 128        # fewer parameters
LABEL_SMOOTHING = 0.1
EARLY_STOP_PATIENCE    = 15        # Increased for large datasets
REDUCE_LR_PATIENCE     = 3   # drop LR faster when validation stalls
REDUCE_LR_FACTOR       = 0.5
PHASE1_REDUCE_LR_PATIENCE = 2

# Multi-label training (for real-world genre classification)
MULTI_LABEL     = True       # Use sigmoid + binary CE instead of softmax
USE_CLASS_WEIGHTS = False    # Don't use class weights for multi-label (imbalance is expected)

# CNN (Custom & ConvNeXt)
CNN_EPOCHS      = 50
CNN_LR          = 2e-4
CNN_DROPOUT     = 0.35
CNN_L2          = 1e-4
CNN_BASE_FILTERS = 32
MUSICNN_BATCH_SIZE = 12
MUSICNN_EPOCHS = 30
MUSICNN_LR = 2e-4
MUSICNN_WEIGHT_DECAY = 1e-4
MUSICNN_DROPOUT = 0.3
MUSICNN_CROP_FRAMES = 384
MUSICNN_BRANCH_FILTERS = 32

# ConvNeXt backbone tuned for extracted mel-spectrogram training on CPU
CONVNEXT_BATCH_SIZE = 8
CONVNEXT_HEAD_EPOCHS = 6
CONVNEXT_FINE_TUNE_EPOCHS = 40
CONVNEXT_HEAD_LR = 1e-3
CONVNEXT_LR     = 8e-5
CONVNEXT_DROPOUT = 0.35
CONVNEXT_L2     = 2e-4
CONVNEXT_UNFREEZE_LAYERS = 40
CONVNEXT_CROP_FRAMES = 768

# Spectro-temporal crop model for long mel-spectrograms
SPECTROTEMP_BATCH_SIZE = 20
SPECTROTEMP_EPOCHS = 40
SPECTROTEMP_LR = 2e-4
SPECTROTEMP_WEIGHT_DECAY = 1e-4
SPECTROTEMP_DROPOUT = 0.3
SPECTROTEMP_LABEL_SMOOTHING = 0.0
SPECTROTEMP_CROP_FRAMES = 512
SPECTROTEMP_FILTERS = [48, 96, 192]
SPECTROTEMP_TRANSFORMER_LAYERS = 3
SPECTROTEMP_HEADS = 6
SPECTROTEMP_EMBED_DIM = 192
SPECTROTEMP_FF_DIM = 512

# ---------------------------------------------------------------------------
# Transformer (ViT-style) Hyperparameters
# ---------------------------------------------------------------------------
TRANS_EPOCHS    = 60
TRANS_LR        = 1e-4
TRANS_PATCH     = 16         # patch size for image splitting
TRANS_DEPTH     = 12         # number of transformer blocks
TRANS_HEADS     = 8          # multi-head attention heads
TRANS_MLP_DIM   = 2048       # MLP hidden dimension
TRANS_DROPOUT   = 0.1        # dropout in transformer

# ---------------------------------------------------------------------------
# YAMNet (Google's pre-trained audio model) Hyperparameters
# ---------------------------------------------------------------------------
YAMNET_HANDLE   = "https://tfhub.dev/google/yamnet/1"  # Pre-trained YAMNet from TF Hub
YAMNET_SAMPLE_RATE = 16_000  # YAMNet requires 16 kHz sample rate
YAMNET_SEG_SECONDS = 0.96    # YAMNet segment length (milliseconds in 1024-sample hops)
YAMNET_SEG_HOP  = 0.48       # Hop between segments (50% overlap)
YAMNET_EPOCHS   = 80         # Training epochs for classifier (more data = longer training)
YAMNET_LR       = 1e-4       # Learning rate for classifier head
YAMNET_DROPOUT  = 0.5        # Dropout in classifier (increased for 600k samples)
YAMNET_L2       = 1e-4       # L2 regularization for classifier weights
YAMNET_DENSE    = 128        # Hidden layer size in classifier (reduced to avoid memorization)
YAMNET_EMB_DIM  = 1024       # YAMNet embedding dimension

EMBED_DIR       = DATA_DIR / "embeddings_yamnet"  # Directory to store YAMNet embeddings

# ---------------------------------------------------------------------------
# PANNs (pretrained audio embeddings) Paths / Hyperparameters
# ---------------------------------------------------------------------------
PANNS_EMBED_DIR = DATA_DIR / "embeddings_panns"
MODEL_PATH_PANNS_CLASSIFIER = OUTPUTS_DIR / "model_panns_classifier.joblib"
THRESHOLDS_PATH_PANNS_CLASSIFIER = OUTPUTS_DIR / "thresholds_panns_classifier.json"
METRICS_EVAL_PANNS_CLASSIFIER = OUTPUTS_DIR / "metrics_eval_panns_classifier.json"
TRAIN_LOG_PANNS_CLASSIFIER = LOG_DIR / "train_panns_classifier.log"
TRAIN_LOG_PANNS_EMBED = LOG_DIR / "extract_embeddings_panns.log"
TRAIN_LOG_PANNS_PIPELINE = LOG_DIR / "audio_low_to_panns_pipeline.log"
PANNS_STATE_PATH = LOG_DIR / "extract_embeddings_panns_state.json"
PANNS_SAMPLE_RATE = 32_000
PANNS_TOP_K = 15
PANNS_CLASSIFIER_KIND = "ensemble"
PANNS_MLP_HIDDEN = (1024, 256)
PANNS_MLP_ALPHA = 1e-4
PANNS_MLP_MAX_ITER = 100
PANNS_MLP_SEED = 99
PANNS_ENSEMBLE_MLP_SMALL = (512, 128)
PANNS_ENSEMBLE_MLP_TINY = (256, 64)
PANNS_ENSEMBLE_PCA_COMPONENTS = 256
PANNS_ENSEMBLE_LOGREG_C = 1.0
PANNS_CHUNK_SECONDS = 10.0
PANNS_CHUNK_HOP_SECONDS = 5.0

# ---------------------------------------------------------------------------
# SpecAugment & Mixup (data augmentation)
# ---------------------------------------------------------------------------
SPEC_TIME_MASKS = 2          # Number of time masks in SpecAugment
SPEC_FREQ_MASKS = 2          # Number of frequency masks
SPEC_TIME_MAX   = 40         # Max time steps to mask
SPEC_FREQ_MAX   = 30         # Max frequency bins to mask
MIXUP_ALPHA     = 1.0        # Beta distribution parameter for mixup
MIXUP_PROB      = 0.5        # Probability of applying mixup to each batch

# ---------------------------------------------------------------------------
# Flask App
# ---------------------------------------------------------------------------
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000
MAX_UPLOAD_MB = 50          # maximum audio file size the UI will accept
