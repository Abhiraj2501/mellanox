"""Model configurations.

`quick` is the default for local (CPU / laptop) training on the 256px
ISIC thumbnails. The original configs (model2/10/12/16) are kept for
GPU machines; they are far too heavy for a laptop CPU.

Expected input resolution of each EfficientNet backbone:
    B0 224 | B1 240 | B2 260 | B3 300 | B4 380 | B5 456 | B6 528 | B7 600
"""
from tensorflow.keras.applications import (EfficientNetB0, EfficientNetB3, EfficientNetB4,
                                           EfficientNetB5, EfficientNetB6, EfficientNetB7)

_COMMON = {
    "target": 9,
    "warmup_epochs": 1,
    "head_epochs": 2,          # epochs with the backbone frozen
    "unfreeze_layers": 60,     # top N backbone layers fine-tuned afterwards (-1 = all)
    "dropout": 0.3,
}


def model_parameter(selected_model):
    model_list = {
        "quick": {**_COMMON, "backbone": EfficientNetB0, "resize": 224, "initial_lr": 1e-3,
                  "finetune_lr": 2e-4, "epochs": 10, "train_batch_size": 32, "name": "Quick_EffB0"},
        "model3": {**_COMMON, "backbone": EfficientNetB3, "resize": 300, "initial_lr": 1e-3,
                   "finetune_lr": 1e-4, "epochs": 12, "train_batch_size": 16, "name": "Model3_EffB3"},
        # ---- original project configurations (need a GPU) ----
        "model2": {**_COMMON, "backbone": EfficientNetB4, "resize": 380, "initial_lr": 3e-4,
                   "finetune_lr": 3e-5, "epochs": 15, "train_batch_size": 8, "name": "Model2_EffB4_No_meta"},
        "model10": {**_COMMON, "backbone": EfficientNetB5, "resize": 448, "initial_lr": 3e-4,
                    "finetune_lr": 3e-5, "epochs": 15, "train_batch_size": 4, "name": "Model10_EffB5_No_meta"},
        "model12": {**_COMMON, "backbone": EfficientNetB6, "resize": 528, "initial_lr": 3e-4,
                    "finetune_lr": 3e-5, "epochs": 15, "train_batch_size": 8, "name": "Model12_EffB6_No_meta"},
        "model16": {**_COMMON, "backbone": EfficientNetB7, "resize": 380, "initial_lr": 1e-4,
                    "finetune_lr": 1e-5, "epochs": 15, "train_batch_size": 4, "name": "Model16_EffB7_No_meta"},
    }
    if selected_model not in model_list:
        raise KeyError(f"Unknown model '{selected_model}'. Choose from: {', '.join(model_list)}")
    return model_list[selected_model]
