
import numpy as np
from config_mtl import Config

class SpectrumAugmentor:
    def __init__(self, config=None):
        if config is None:
            config = Config
        self.peak_dropout_prob = config.AUG_PEAK_DROPOUT_PROB
        self.peak_dropout_rate = config.AUG_PEAK_DROPOUT_RATE
        self.intensity_noise_prob = config.AUG_INTENSITY_NOISE_PROB
        self.intensity_noise_level = config.AUG_INTENSITY_NOISE_LEVEL
        self.mz_jitter_prob = config.AUG_MZ_JITTER_PROB
        self.mz_jitter_std = config.AUG_MZ_JITTER_STD
        self.min_peaks = config.MIN_PEAKS
    def __call__(self, mz, intensity):
        mz_aug = mz.copy()
        intensity_aug = intensity.copy()
        n_peaks = len(mz_aug)
        if n_peaks >= 20:  
            if np.random.rand() < self.peak_dropout_prob:
                max_drop_ratio = (n_peaks - self.min_peaks) / n_peaks
                drop_prob = min(self.peak_dropout_rate, max_drop_ratio * 0.8)
                mask = np.random.rand(n_peaks) > drop_prob
                if mask.sum() < self.min_peaks:
                    keep_indices = np.random.choice(n_peaks, self.min_peaks, replace=False)
                    mask = np.zeros(n_peaks, dtype=bool)
                    mask[keep_indices] = True
                base_peak_idx = np.argmax(intensity_aug)
                mask[base_peak_idx] = True
                mz_aug = mz_aug[mask]
                intensity_aug = intensity_aug[mask]
        if np.random.rand() < self.intensity_noise_prob:
            noise = np.random.normal(0, self.intensity_noise_level,
                                      size=intensity_aug.shape)
            intensity_aug = np.clip(intensity_aug + noise, 0, 1)
        if np.random.rand() < self.mz_jitter_prob:
            jitter = np.random.normal(0, self.mz_jitter_std, size=mz_aug.shape)
            mz_aug = mz_aug + jitter
            sort_idx = np.argsort(mz_aug)
            mz_aug = mz_aug[sort_idx]
            intensity_aug = intensity_aug[sort_idx]
        return mz_aug, intensity_aug