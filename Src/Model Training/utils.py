"""Shared helpers: project paths, SSL fix, LR scheduler and plotting."""
import os
import ssl
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]          # repo root (melanox/)
DATA_DIR = ROOT / "Data"
PROCESSED_CSV_DIR = DATA_DIR / "Processed CSV's"
IMAGE_DIR = DATA_DIR / "images"                      # downloaded thumbnails
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
LOG_DIR = ARTIFACTS_DIR / "logs"
PLOT_DIR = ARTIFACTS_DIR / "plots"
PREDICTION_DIR = ARTIFACTS_DIR / "predictions"

CLASS_INFO = {
    "MEL": ("Melanoma", "malignant"),
    "NV": ("Melanocytic nevus (mole)", "benign"),
    "BCC": ("Basal cell carcinoma", "malignant"),
    "AK": ("Actinic keratosis", "pre-cancerous"),
    "BKL": ("Benign keratosis", "benign"),
    "DF": ("Dermatofibroma", "benign"),
    "VASC": ("Vascular lesion", "benign"),
    "SCC": ("Squamous cell carcinoma", "malignant"),
    "UNK": ("Unknown / other benign", "benign"),
}


def fix_ssl_certificates():
    """python.org macOS builds ship without CA certs; point Python at certifi."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        ssl._create_default_https_context = (
            lambda *a, **k: ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass


def append_path(df, path):
    """Turn the 'image' id column into absolute .jpg file paths."""
    df = df.copy()
    df["image"] = [os.path.join(str(path), f"{fn}.jpg") for fn in df["image"]]
    return df


# ------------------------------------------------------ warmup + cosine LR
def cosine_decay_with_warmup(global_step, learning_rate_base, total_steps,
                             warmup_learning_rate=0.0, warmup_steps=0,
                             hold_base_rate_steps=0):
    """Cosine decay schedule with a linear warm-up (Loshchilov & Hutter, 2017)."""
    if total_steps < warmup_steps:
        raise ValueError("total_steps must be larger or equal to warmup_steps.")
    lr = 0.5 * learning_rate_base * (1 + np.cos(
        np.pi * (global_step - warmup_steps - hold_base_rate_steps)
        / float(max(1, total_steps - warmup_steps - hold_base_rate_steps))))
    if hold_base_rate_steps > 0:
        lr = np.where(global_step > warmup_steps + hold_base_rate_steps, lr, learning_rate_base)
    if warmup_steps > 0:
        slope = (learning_rate_base - warmup_learning_rate) / warmup_steps
        warmup_rate = slope * global_step + warmup_learning_rate
        lr = np.where(global_step < warmup_steps, warmup_rate, lr)
    return float(np.where(global_step > total_steps, 0.0, lr))


def make_warmup_scheduler(learning_rate_base, total_steps, warmup_learning_rate=0.0,
                          warmup_steps=0, hold_base_rate_steps=0):
    from tensorflow import keras

    class WarmUpCosineDecayScheduler(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.global_step = 0
            self.learning_rates = []

        def on_train_batch_begin(self, batch, logs=None):
            lr = cosine_decay_with_warmup(self.global_step, learning_rate_base, total_steps,
                                          warmup_learning_rate, warmup_steps,
                                          hold_base_rate_steps)
            self.model.optimizer.learning_rate.assign(lr)

        def on_train_batch_end(self, batch, logs=None):
            self.global_step += 1
            self.learning_rates.append(float(self.model.optimizer.learning_rate.numpy()))

    return WarmUpCosineDecayScheduler()


# ----------------------------------------------------------------- plots
def save_plot(history, save_prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, title in [("accuracy", "Model accuracy"), ("loss", "Model loss")]:
        plt.figure()
        plt.plot(history[metric])
        plt.plot(history["val_" + metric])
        plt.title(title)
        plt.ylabel(metric.capitalize())
        plt.xlabel("Epoch")
        plt.legend(["Train", "Validation"], loc="upper left")
        plt.savefig(f"{save_prefix}_{metric}.jpg", dpi=110, bbox_inches="tight")
        plt.close()
