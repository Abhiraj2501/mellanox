"""Model definition, augmentation pipeline and data generator."""
import math

import cv2
import numpy as np
import albumentations as A
from tensorflow import keras
from tensorflow.keras import layers


# ------------------------------------------------------------------ model
def EffNet(input_size, num_classes, pretrained_model, lr_rate, dropout=0.3,
           print_model_summary=False):
    """EfficientNet backbone (ImageNet weights) + classification head.

    Built as one flat functional graph so the last conv layer
    ('top_activation') is reachable for Grad-CAM in the UI.
    EfficientNet does its own input scaling, so feed raw 0-255 RGB.
    """
    inputs = keras.Input(shape=input_size, name="image")
    base_model = pretrained_model(weights="imagenet", include_top=False, input_tensor=inputs)
    x = layers.GlobalAveragePooling2D(name="avg_pool")(base_model.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(dropout / 2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_layer")(x)
    model = keras.Model(inputs, outputs, name="skin_lesion_classifier")

    set_backbone_trainable(model, base_model, n_layers=0)
    compile_model(model, lr_rate)
    if print_model_summary:
        model.summary()
    return model, base_model


def set_backbone_trainable(model, base_model, n_layers):
    """Freeze the backbone, then unfreeze its top `n_layers` (-1 = all).
    BatchNorm layers stay frozen, as in the original project."""
    backbone = base_model.layers
    for layer in backbone:
        layer.trainable = False
    if n_layers != 0:
        start = 0 if n_layers < 0 else max(0, len(backbone) - n_layers)
        for layer in backbone[start:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True


def compile_model(model, lr_rate):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_rate),
                  loss="categorical_crossentropy", metrics=["accuracy"])


# ---------------------------------------------------------- augmentation
def augment_images(image_size):
    """Same recipe as the original project, ported to albumentations 2.x."""
    transforms_train = A.Compose([
        A.Transpose(p=0.5),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Rotate(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5),
            A.MedianBlur(blur_limit=5),
            A.GaussianBlur(blur_limit=(3, 5)),
            A.GaussNoise(std_range=(0.02, 0.08)),
        ], p=0.5),
        A.OneOf([
            A.OpticalDistortion(distort_limit=0.5),
            A.GridDistortion(num_steps=5, distort_limit=0.3),
            A.ElasticTransform(alpha=3),
        ], p=0.3),
        A.CLAHE(clip_limit=4.0, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        A.Affine(translate_percent=(-0.1, 0.1), scale=(0.9, 1.1), rotate=(-15, 15), p=0.85),
        A.Resize(height=image_size, width=image_size),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(0.1, 0.375),
                        hole_width_range=(0.1, 0.375), p=0.5),
    ])
    transforms_eval = A.Compose([A.Resize(height=image_size, width=image_size)])
    return transforms_train, transforms_eval, transforms_eval


def load_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class ImageSequence(keras.utils.PyDataset):
    """Batches (image, one-hot label) from a list of file paths."""

    def __init__(self, paths, labels, num_classes, transform, batch_size,
                 shuffle=False, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.paths = np.asarray(paths)
        self.labels = None if labels is None else np.asarray(labels)
        self.num_classes = num_classes
        self.transform = transform
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.paths))
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.paths) / self.batch_size)

    def __getitem__(self, idx):
        ids = self.order[idx * self.batch_size:(idx + 1) * self.batch_size]
        x = np.stack([self.transform(image=load_image(self.paths[i]))["image"] for i in ids])
        x = x.astype("float32")
        if self.labels is None:
            return x
        y = keras.utils.to_categorical(self.labels[ids], self.num_classes)
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def data_generator(train_df, val_df, class_names, transforms_train, transforms_val,
                   train_batch_size, validation_batch_size, seed=42, workers=4):
    index = {c: i for i, c in enumerate(class_names)}
    common = dict(num_classes=len(class_names), workers=workers, use_multiprocessing=False)
    train_gen = ImageSequence(train_df["image"], train_df["diagnosis"].map(index),
                              transform=transforms_train, batch_size=train_batch_size,
                              shuffle=True, seed=seed, **common)
    val_gen = ImageSequence(val_df["image"], val_df["diagnosis"].map(index),
                            transform=transforms_val, batch_size=validation_batch_size, **common)
    return train_gen, val_gen
