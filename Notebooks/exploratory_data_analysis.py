"""Exploratory data analysis (converted from 'Exploratory Data Analysis.ipynb').

Prints dataset summaries and saves the charts to artifacts/eda/.

    python Notebooks/exploratory_data_analysis.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "Raw CSV's"
PROCESSED = ROOT / "Data" / "Processed CSV's"
OUT = ROOT / "artifacts" / "eda"


def save(name):
    path = OUT / f"{name}.png"
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")
    print(f"  chart saved: {path.relative_to(ROOT)}")


def plot_count(df, feature, title, name, size=4, rotate_axis=False):
    f, ax = plt.subplots(1, 1, figsize=(3 * size, 2 * size))
    total = float(len(df))
    sns.countplot(x=df[feature], order=df[feature].value_counts().index, ax=ax)
    ax.set_title(title)
    if rotate_axis:
        ax.tick_params(axis="x", rotation=90)
    for p in ax.patches:
        ax.text(p.get_x() + p.get_width() / 2., p.get_height() + 3,
                "{:1.2f}%".format(100 * p.get_height() / total), ha="center", fontsize=8)
    save(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- load
    sample_submission_2020 = pd.read_csv(RAW / "2020" / "sample_submission.csv")
    test_2020 = pd.read_csv(RAW / "2020" / "test.csv")
    train_2020 = pd.read_csv(RAW / "2020" / "train.csv")

    train_gt_2019 = pd.read_csv(RAW / "2019" / "ISIC_2019_Training_GroundTruth.csv")
    test_2019 = pd.read_csv(RAW / "2019" / "Patient MetaData" / "ISIC_2019_Test_Metadata.csv")
    train_2019 = pd.read_csv(RAW / "2019" / "Patient MetaData" / "ISIC_2019_Training_Metadata.csv")

    train_gt_2018 = pd.read_csv(RAW / "2018" / "Training" / "ISIC2018_Task3_Training_GroundTruth.csv")
    valid_gt_2018 = pd.read_csv(RAW / "2018" / "Validation" / "ISIC2018_Task3_Validation_GroundTruth.csv")
    train_2018 = pd.read_csv(RAW / "2018" / "ISIC2018_Task3_Training_LesionGroupings.csv")

    processed_9 = pd.read_csv(PROCESSED / "train_2020_and_2019_with_9_Labels.csv")
    processed_pd = pd.read_csv(PROCESSED / "train_2020_and_2019_withPateintDetail_9_labels.csv")

    # ---------------------------------------------------------- shapes
    print("=== Raw dataset shapes ===")
    for label, df in [("2020 sample_submission", sample_submission_2020), ("2020 test", test_2020),
                      ("2020 train", train_2020), ("2019 train ground truth", train_gt_2019),
                      ("2019 test metadata", test_2019), ("2019 train metadata", train_2019),
                      ("2018 train ground truth", train_gt_2018), ("2018 validation ground truth", valid_gt_2018),
                      ("2018 lesion groupings", train_2018)]:
        print(f"  {label:30s} {df.shape}")

    print("\n=== Image counts ===")
    print("2020 train:", train_2020["image_name"].count(), "| 2020 test:", test_2020["image_name"].count())
    print("2019 train:", train_2019["image"].count(), "| 2019 test:", test_2019["image"].count())
    print("2018 train:", train_2018["image"].count(), "| 2018 validation:", valid_gt_2018["image"].count())

    print("\n=== 2020 train sample ===")
    print(train_2020.head().to_string())

    # ---------------------------------------------------------- nulls
    print("\n=== Missing values ===")
    for label, df in [("2020 train", train_2020), ("2020 test", test_2020),
                      ("2019 train metadata", train_2019), ("2019 test metadata", test_2019),
                      ("Processed (9 labels)", processed_9), ("Processed (with patient detail)", processed_pd)]:
        nulls = df.isnull().sum()
        nulls = nulls[nulls > 0]
        print(f"  {label}: " + (", ".join(f"{k}={v}" for k, v in nulls.items()) if len(nulls) else "none"))

    print("\n=== Processed data ===")
    print(processed_9.shape, processed_pd.shape)
    print(processed_9["diagnosis"].value_counts().to_string())

    # ---------------------------------------------------------- charts
    print("\n=== Charts ===")
    plot_count(test_2020, "age_approx", "Patient approximate age (test) - count and percent", "age_test_2020")
    plot_count(train_2020, "age_approx", "Patient approximate age (train) - count and percent", "age_train_2020")

    z = (train_2020.groupby(["target", "sex", "age_approx"])["benign_malignant"]
         .count().to_frame().reset_index())
    sns.catplot(x="target", y="benign_malignant", hue="sex", data=z, kind="bar")
    plt.ylabel("Count")
    plt.xlabel("benign:0 vs malignant:1")
    save("target_by_sex_2020")

    sns.catplot(x="diagnosis", y="age_approx", data=processed_pd, kind="bar")
    plt.title("Mean age per diagnosis (processed)")
    save("age_by_diagnosis")

    plt.figure(figsize=(7, 5))
    sns.countplot(y="diagnosis", data=processed_9, order=processed_9["diagnosis"].value_counts().index)
    plt.title("Class distribution (processed, 9 labels)")
    save("class_distribution")

    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x="target", data=train_2020)
    ax.set(xlabel="Target (0 = benign, 1 = malignant)", ylabel="Count", title="2020 class imbalance")
    save("class_imbalance_2020")


if __name__ == "__main__":
    main()
