"""Train the skin-lesion classifier locally (no Azure needed).

    python download_images.py          # once: fetch images
    python main_run.py                 # train the default 'quick' model
    python main_run.py --model model3 --epochs 15 --yes

Outputs go to <repo>/artifacts/ : models/, logs/, plots/, predictions/.
"""
import argparse
import json
import os
import sys
import time

import utils
utils.fix_ssl_certificates()
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

import pre_train
from model_param import model_parameter


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="quick", help="quick | model3 | model2 | model10 | model12 | model16")
    p.add_argument("--epochs", type=int, help="fine-tuning epochs (overrides config)")
    p.add_argument("--batch-size", type=int, help="overrides config")
    p.add_argument("--labels", default=str(utils.IMAGE_DIR / "train_labels.csv"))
    p.add_argument("--image-dir", default=str(utils.IMAGE_DIR / "train"))
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--yes", "-y", action="store_true", help="don't ask before training")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = model_parameter(args.model)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["train_batch_size"] = args.batch_size
    keras.utils.set_random_seed(args.seed)

    for d in (utils.MODEL_DIR, utils.LOG_DIR, utils.PLOT_DIR, utils.PREDICTION_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ data
    if not os.path.exists(args.labels):
        sys.exit(f"Label file not found: {args.labels}\nRun `python download_images.py` first.")
    label = pd.read_csv(args.labels)
    label = utils.append_path(label, args.image_dir)
    label = label[label["image"].map(os.path.exists)].reset_index(drop=True)
    if label.empty:
        sys.exit("No images found. Run `python download_images.py` first.")

    class_names = sorted(label["diagnosis"].unique())
    train_df, val_df = train_test_split(label, test_size=args.val_split, random_state=args.seed,
                                        stratify=label["diagnosis"])
    weights = compute_class_weight("balanced", classes=np.array(class_names), y=train_df["diagnosis"])
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    size = cfg["resize"]
    print("\n################ Configuration ################")
    print(f"Model:        {args.model} ({cfg['backbone'].__name__}, {size}x{size})")
    print(f"Classes:      {class_names}")
    print(f"Train / Val:  {len(train_df)} / {len(val_df)} images")
    print(f"Epochs:       {cfg['head_epochs']} (head) + {cfg['epochs']} (fine-tune)")
    print(f"Batch size:   {cfg['train_batch_size']}\n")

    if not args.yes:
        if input("Do you want to start training the model? [y]es OR [n]o: ").strip().lower() not in ("y", "yes"):
            sys.exit("Training is cancelled.")

    t_train, t_eval, _ = pre_train.augment_images(size)
    train_gen, val_gen = pre_train.data_generator(
        train_df, val_df, class_names, t_train, t_eval, cfg["train_batch_size"],
        cfg["train_batch_size"], seed=args.seed, workers=args.workers)

    model, base = pre_train.EffNet((size, size, 3), len(class_names), cfg["backbone"],
                                   cfg["initial_lr"], dropout=cfg["dropout"])

    name = cfg["name"]
    model_path = utils.MODEL_DIR / f"{name}.keras"
    started = time.time()

    # -------------------------------------- phase 1: train the new head only
    print("\n---------- Phase 1: training classification head (backbone frozen) ----------")
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=cfg["head_epochs"],
                   class_weight=class_weight, verbose=1)

    # ------------------------- phase 2: fine-tune top of backbone, warmup+cosine
    print(f"\n---------- Phase 2: fine-tuning top {cfg['unfreeze_layers']} backbone layers ----------")
    pre_train.set_backbone_trainable(model, base, cfg["unfreeze_layers"])
    pre_train.compile_model(model, cfg["finetune_lr"])
    steps = len(train_gen)
    callbacks = [
        utils.make_warmup_scheduler(cfg["finetune_lr"], total_steps=cfg["epochs"] * steps,
                                    warmup_learning_rate=cfg["finetune_lr"] / 10,
                                    warmup_steps=cfg["warmup_epochs"] * steps),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss", save_best_only=True, verbose=1),
        keras.callbacks.CSVLogger(str(utils.LOG_DIR / f"{name}.csv")),
    ]
    h2 = model.fit(train_gen, validation_data=val_gen, epochs=cfg["epochs"],
                   class_weight=class_weight, callbacks=callbacks, verbose=1)
    minutes = (time.time() - started) / 60

    history = {k: h1.history[k] + h2.history[k] for k in h2.history if k in h1.history}
    utils.save_plot(history, str(utils.PLOT_DIR / name))

    # ------------------------------------------------------- evaluation
    print("\n---------- Evaluating on validation set ----------")
    probs = model.predict(val_gen, verbose=1)
    y_pred = probs.argmax(1)
    y_true = val_df["diagnosis"].map({c: i for i, c in enumerate(class_names)}).to_numpy()
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3, zero_division=0)
    print(report)
    (utils.LOG_DIR / f"{name}_classification_report.txt").write_text(report)
    save_confusion_matrix(confusion_matrix(y_true, y_pred), class_names,
                          utils.PLOT_DIR / f"{name}_confusion_matrix.jpg")

    val_out = val_df.assign(predicted=[class_names[i] for i in y_pred],
                            confidence=probs.max(1).round(4))
    val_out.to_csv(utils.PREDICTION_DIR / f"{name}_validation_predictions.csv", index=False)

    # ------------------------------------- predict on unlabeled test images
    test_csv = utils.IMAGE_DIR / "test_images.csv"
    if test_csv.exists():
        test_df = utils.append_path(pd.read_csv(test_csv), utils.IMAGE_DIR / "test")
        test_df = test_df[test_df["image"].map(os.path.exists)]
        if len(test_df):
            gen = pre_train.ImageSequence(test_df["image"], None, len(class_names), t_eval,
                                          cfg["train_batch_size"])
            tp = model.predict(gen, verbose=0)
            pd.DataFrame({"Filename": test_df["image"].map(os.path.basename),
                          "Predictions": [class_names[i] for i in tp.argmax(1)],
                          "Confidence": tp.max(1).round(4)}
                         ).to_csv(utils.PREDICTION_DIR / f"{name}_test_prediction.csv", index=False)

    # ------------------------------------------------------------- save
    model.save(model_path)
    acc = float((y_pred == y_true).mean())
    meta = {"model_file": model_path.name, "config": args.model, "backbone": cfg["backbone"].__name__,
            "image_size": size, "class_names": class_names, "val_accuracy": round(acc, 4),
            "train_images": len(train_df), "val_images": len(val_df),
            "training_minutes": round(minutes, 1),
            "val_split_csv": f"predictions/{name}_validation_predictions.csv"}
    (utils.MODEL_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))

    print(f"\n---------------------- Completed Model Training ({minutes:.1f} min) ----------------------")
    print(f"Validation accuracy: {acc:.3f}")
    print(f"Model saved to:      {model_path}")
    print("Launch the UI:       streamlit run app.py   (from the repo root)")


def save_confusion_matrix(cm, class_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix (validation set)")
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
