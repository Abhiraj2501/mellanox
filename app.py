"""Skin lesion classifier — interactive test UI.

    streamlit run app.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Src" / "Model Training"))
from utils import CLASS_INFO  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
SAMPLE_DIR = ROOT / "Data" / "Sample Images"
TEST_DIR = ROOT / "Data" / "images" / "test"
LABELS_CSV = ROOT / "Data" / "Processed CSV's" / "train_2020_and_2019_with_9_Labels.csv"

RISK_COLOR = {"malignant": "#d64545", "pre-cancerous": "#e0912f", "benign": "#2f9e6e"}

st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.pred-card {border-radius: 14px; padding: 18px 22px; color: white; margin-bottom: 12px;}
.pred-card h2 {margin: 0; color: white; font-size: 1.7rem;}
.pred-card p {margin: 4px 0 0 0; opacity: .92;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem;
       background:rgba(255,255,255,.22); margin-left:8px; vertical-align:middle;}
.truth {padding:8px 12px; border-radius:10px; border:1px solid rgba(128,128,128,.35); margin-bottom:10px;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------- loading
def list_models():
    out = {}
    for meta_path in sorted(MODEL_DIR.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        if (MODEL_DIR / meta["model_file"]).exists():
            out[meta_path.stem] = meta
    return out


@st.cache_resource(show_spinner="Loading model…")
def load_model(model_file):
    from tensorflow import keras
    model = keras.models.load_model(MODEL_DIR / model_file, compile=False)
    try:
        grad_model = keras.Model(model.inputs,
                                 [model.get_layer("top_activation").output, model.output])
    except ValueError:
        grad_model = None
    return model, grad_model


@st.cache_data
def known_labels():
    try:
        return pd.read_csv(LABELS_CSV).set_index("image")["diagnosis"].to_dict()
    except FileNotFoundError:
        return {}


@st.cache_data
def read_image(path, max_side=900):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    scale = max_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def to_rgb(uploaded):
    img = np.array(Image.open(uploaded).convert("RGB"))
    scale = 900 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


# ----------------------------------------------------------- inference
def preprocess(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype("float32")[None]


def predict(model, img, size):
    return model.predict(preprocess(img, size), verbose=0)[0]


def predict_batch(model, imgs, size, batch=32):
    out = []
    for i in range(0, len(imgs), batch):
        x = np.concatenate([preprocess(im, size) for im in imgs[i:i + batch]])
        out.append(model.predict(x, verbose=0))
    return np.concatenate(out)


def grad_cam(grad_model, img, size, class_idx):
    import tensorflow as tf
    x = tf.convert_to_tensor(preprocess(img, size))
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(0.55 * img + 0.45 * heat)


# ------------------------------------------------------------- widgets
def prediction_card(code, prob):
    name, risk = CLASS_INFO.get(code, (code, "benign"))
    st.markdown(
        f"""<div class="pred-card" style="background:{RISK_COLOR[risk]}">
        <p>Top prediction <span class="pill">{risk.upper()}</span></p>
        <h2>{name} ({code})</h2><p>Confidence {prob:.1%}</p></div>""",
        unsafe_allow_html=True)


def probability_table(probs, class_names):
    df = pd.DataFrame({
        "Class": [f"{c} — {CLASS_INFO.get(c, (c,))[0]}" for c in class_names],
        "Risk": [CLASS_INFO.get(c, ("", "benign"))[1] for c in class_names],
        "Probability": probs,
    }).sort_values("Probability", ascending=False)
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Probability": st.column_config.ProgressColumn(
                     "Probability", format="percent", min_value=0.0, max_value=1.0)})


def analyse(img, model, grad_model, meta, true_label=None, key=""):
    class_names, size = meta["class_names"], meta["image_size"]
    probs = predict(model, img, size)
    top = int(probs.argmax())

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        show_cam = grad_model is not None and st.toggle(
            "Show heat-map (Grad-CAM: where the model is looking)", key=f"cam_{key}")
        st.image(grad_cam(grad_model, img, size, top) if show_cam else img, width="stretch")
    with right:
        prediction_card(class_names[top], float(probs[top]))
        if true_label:
            ok = true_label == class_names[top]
            st.markdown(f"<div class='truth'>Ground truth: <b>{true_label} — "
                        f"{CLASS_INFO.get(true_label, (true_label,))[0]}</b> &nbsp; "
                        f"{'✅ correct' if ok else '❌ incorrect'}</div>", unsafe_allow_html=True)
        malignant = sum(float(p) for c, p in zip(class_names, probs)
                        if CLASS_INFO.get(c, ("", "benign"))[1] != "benign")
        st.metric("Combined malignant / pre-cancerous probability", f"{malignant:.1%}")
        probability_table(probs, class_names)


# -------------------------------------------------------------- layout
models = list_models()
st.title("🔬 Skin Lesion Classifier")
st.caption("EfficientNet classifier for 9 classes of skin lesion (ISIC 2019/2020 data). "
           "**Research demo only, not a medical device and not a diagnosis.**")

if not models:
    st.error("No trained model found in `artifacts/models/`.")
    st.code("cd 'Src/Model Training'\npython download_images.py\npython main_run.py --yes", language="bash")
    st.stop()

with st.sidebar:
    st.header("Model")
    choice = st.selectbox("Trained model", list(models), label_visibility="collapsed")
    meta = models[choice]
    model, grad_model = load_model(meta["model_file"])
    c1, c2 = st.columns(2)
    c1.metric("Val accuracy", f"{meta['val_accuracy']:.1%}")
    c2.metric("Input", f"{meta['image_size']}px")
    st.caption(f"{meta['backbone']} · trained on {meta['train_images']} images · "
               f"{meta['training_minutes']} min")
    st.divider()
    st.subheader("Classes")
    for c in meta["class_names"]:
        name, risk = CLASS_INFO.get(c, (c, "benign"))
        st.markdown(f"<span style='color:{RISK_COLOR[risk]}'>●</span> **{c}** {name}",
                    unsafe_allow_html=True)

tab_single, tab_batch, tab_report = st.tabs(["🖼️ Test an image", "🧪 Batch test", "📊 Model report"])

val_csv = ARTIFACTS / meta.get("val_split_csv", "")
val_df = pd.read_csv(val_csv) if val_csv.is_file() else pd.DataFrame()

# ---------------------------------------------------------- single image
with tab_single:
    source = st.radio("Image source", ["Upload your own", "Held-out validation images (labeled)",
                                       "Project sample images", "Unlabeled test images"],
                      horizontal=True)
    img, truth, key = None, None, "x"
    if source == "Upload your own":
        up = st.file_uploader("Dermoscopic image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up:
            img, key = to_rgb(up), up.name
    else:
        if source.startswith("Held-out"):
            options = {f"{Path(p).stem}  [{d}]": (p, d)
                       for p, d in zip(val_df.get("image", []), val_df.get("diagnosis", []))}
            if not options:
                st.info("No validation split found for this model.")
        else:
            folder = SAMPLE_DIR if source.startswith("Project") else TEST_DIR
            labels = known_labels()
            files = sorted(folder.glob("*.jpg")) if folder.exists() else []
            options = {}
            for f in files:
                lab = labels.get(f.stem) if source.startswith("Project") else None
                options[f"{f.stem}" + (f"  [{lab}]" if lab else "")] = (str(f), lab)
            if not options:
                st.info(f"No images in {folder}. Run `python download_images.py`.")
        if options:
            names = list(options)
            if f"idx_{source}" not in st.session_state:
                st.session_state[f"idx_{source}"] = 0
            c1, c2 = st.columns([5, 1])
            if c2.button("🎲 Random", width="stretch"):
                st.session_state[f"idx_{source}"] = int(np.random.randint(len(names)))
            sel = c1.selectbox(f"{len(names)} images", names, index=st.session_state[f"idx_{source}"],
                               label_visibility="collapsed")
            path, truth = options[sel]
            img, key = read_image(path), Path(path).stem
    if img is not None:
        st.divider()
        analyse(img, model, grad_model, meta, true_label=truth, key=key)

# ----------------------------------------------------------- batch test
with tab_batch:
    if val_df.empty:
        st.info("No labeled validation images available for this model.")
    else:
        st.write("Run the model on random held-out validation images (never seen during training).")
        c1, c2, c3 = st.columns([2, 2, 1])
        n = c1.slider("Number of images", 6, min(120, len(val_df)), 24, step=6)
        classes = c2.multiselect("Only these classes (optional)", meta["class_names"])
        go = c3.button("▶ Run", type="primary", width="stretch")
        if go:
            pool = val_df[val_df["diagnosis"].isin(classes)] if classes else val_df
            batch = pool.sample(min(n, len(pool)))
            imgs = [read_image(p, 400) for p in batch["image"]]
            with st.spinner("Predicting…"):
                probs = predict_batch(model, imgs, meta["image_size"])
            preds = [meta["class_names"][i] for i in probs.argmax(1)]
            correct = np.array(preds) == batch["diagnosis"].to_numpy()
            m1, m2, m3 = st.columns(3)
            m1.metric("Images", len(batch))
            m2.metric("Correct", int(correct.sum()))
            m3.metric("Accuracy", f"{correct.mean():.1%}")
            cols = st.columns(6)
            for i, (im, true, pred, pr, ok) in enumerate(
                    zip(imgs, batch["diagnosis"], preds, probs.max(1), correct)):
                with cols[i % 6]:
                    st.image(im, width="stretch")
                    st.markdown(f"{'✅' if ok else '❌'} **{pred}** {pr:.0%}<br>"
                                f"<small>true: {true}</small>", unsafe_allow_html=True)

# ---------------------------------------------------------- model report
with tab_report:
    name = Path(meta["model_file"]).stem
    plots = ARTIFACTS / "plots"
    c1, c2 = st.columns(2)
    for col, suffix, title in [(c1, "accuracy", "Accuracy"), (c2, "loss", "Loss")]:
        p = plots / f"{name}_{suffix}.jpg"
        if p.exists():
            col.subheader(title)
            col.image(str(p), width="stretch")
    c1, c2 = st.columns([1.2, 1])
    cm = plots / f"{name}_confusion_matrix.jpg"
    if cm.exists():
        c1.subheader("Confusion matrix")
        c1.image(str(cm), width="stretch")
    rep = ARTIFACTS / "logs" / f"{name}_classification_report.txt"
    if rep.exists():
        c2.subheader("Per-class metrics")
        c2.code(rep.read_text())
    eda = sorted((ARTIFACTS / "eda").glob("*.png"))
    if eda:
        with st.expander("Dataset charts (from exploratory_data_analysis.py)"):
            cols = st.columns(2)
            for i, p in enumerate(eda):
                cols[i % 2].image(str(p), caption=p.stem, width="stretch")
