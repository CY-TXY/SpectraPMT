import torch
from pathlib import Path


class Config:
    USE_SPECTRUM=True
    USE_FOURIER=True
    USE_PRECURSOR=True
    USE_AUGMENTATION=False
    USE_SINUSOIDAL=True
    # ============ 路径配置 ============
    TRAIN_DATA_PATH = "train.csv"
    VAL_DATA_PATH = "val.csv"
    TEST_DATA_PATH = "test.csv"
    CHECKPOINT_DIR = "./checkpoints_mtl"
    LOG_DIR = "./logs_mtl"
    RESULTS_DIR = "./results_mtl"

    # ============ 数据增强 ============
    AUG_PEAK_DROPOUT_PROB = 0
    AUG_PEAK_DROPOUT_RATE = 0
    AUG_INTENSITY_NOISE_PROB = 1
    AUG_INTENSITY_NOISE_LEVEL = 0.1
    AUG_MZ_JITTER_PROB = 0
    AUG_MZ_JITTER_STD = 0

    # ======== 数据范围 ============
    MZ_MIN = 45.0
    MZ_MAX = 1500.0
    TARGET_PEAKS = 200
    MIN_PEAKS = 5
    MAX_PEAKS = 200
    # Transformer
    D_MODEL = 128
    N_LAYERS = 1
    N_HEADS = 4
    DROPOUT=0.3

    # ============ 其他 ============
    NUM_WORKERS = 4
    SEED = 2026
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    LOG_EVERY_N_STEPS = 10
    SAVE_TOP_K = 1

    @classmethod
    def create_dirs(cls):
        Path(cls.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.LOG_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    @classmethod
    def print_config(cls):
        print("\n" + "=" * 80)
        print(" CONFIGURATION")
        print("=" * 80)
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                print(f"  {key:30s}: {value}")
        print("=" * 80 + "\n")