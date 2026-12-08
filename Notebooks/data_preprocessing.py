"""Data preprocessing (converted from 'Data Preprocessing.ipynb').

Merges the ISIC 2020, 2019 and 2018 label/metadata CSVs into the
processed CSVs used for training.

    python Notebooks/data_preprocessing.py                 # writes Data/Processed CSV's/
    python Notebooks/data_preprocessing.py --out /tmp/x    # write somewhere else
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "Raw CSV's"


def load_raw():
    return {
        "2020_train": pd.read_csv(RAW / "2020" / "train.csv"),
        "2020_test": pd.read_csv(RAW / "2020" / "test.csv"),
        "2020_duplicates": pd.read_csv(RAW / "2020" / "Duplicates" / "2020_Challenge_duplicates.csv"),
        "2019_train_GT": pd.read_csv(RAW / "2019" / "ISIC_2019_Training_GroundTruth.csv"),
        "2019_train_MD": pd.read_csv(RAW / "2019" / "Patient MetaData" / "ISIC_2019_Training_Metadata.csv"),
        "2019_test_MD": pd.read_csv(RAW / "2019" / "Patient MetaData" / "ISIC_2019_Test_Metadata.csv"),
        "2018_valid_GT": pd.read_csv(RAW / "2018" / "Validation" / "ISIC2018_Task3_Validation_GroundTruth.csv"),
    }


def wide_to_long(df):
    """One-hot ground-truth table -> (image, diagnosis) rows."""
    long = (pd.melt(df, id_vars="image", var_name="diagnosis", value_name="value")
            .sort_values("image").reset_index(drop=True))
    long = long[long["value"] == 1].drop(columns="value").reset_index(drop=True)
    return long


def transform_2020(train, test, duplicates):
    train = train.drop(columns=["benign_malignant", "target"])
    train = train.replace({"diagnosis": {
        "unknown": "UNK", "nevus": "NV", "melanoma": "MEL",
        "seborrheic keratosis": "BKL", "lentigo NOS": "BKL", "lichenoid keratosis": "BKL",
        "solar lentigo": "BKL", "cafe-au-lait macule": "UNK",
        "atypical melanocytic proliferation": "UNK",
    }})
    rename = {"anatom_site_general_challenge": "anatom_site_general", "image_name": "image"}
    train, test = train.rename(columns=rename), test.rename(columns=rename)

    train[["anatom_site_general", "sex"]] = train[["anatom_site_general", "sex"]].fillna("unknown")
    train["age_approx"] = train["age_approx"].fillna(50)
    test["anatom_site_general"] = test["anatom_site_general"].fillna("unknown")

    # Remove duplicate images listed by the challenge organisers
    dup_train = duplicates.loc[duplicates["partition"] == "train", "ISIC_id"]
    dup_test = duplicates.loc[duplicates["partition"] == "test", "ISIC_id"]
    train = train[~train["image"].isin(dup_train)]
    test = test[~test["image"].isin(dup_test)]
    print("2020 train / test after removing duplicates:", train.shape, test.shape)
    return train, test


def transform_2019(gt, md_train, md_test):
    # Note: the 2019 dataset is a strict superset of 2018.
    combined = wide_to_long(gt).merge(md_train, on="image").drop(columns="lesion_id")
    combined[["anatom_site_general", "sex"]] = combined[["anatom_site_general", "sex"]].fillna("unknown")
    combined["age_approx"] = combined["age_approx"].fillna(55)

    md_test[["anatom_site_general", "sex"]] = md_test[["anatom_site_general", "sex"]].fillna("unknown")
    md_test["age_approx"] = md_test["age_approx"].fillna(60)
    print("2019 train / test:", combined.shape, md_test.shape)
    return combined, md_test


def transform_2018(valid_gt):
    long = wide_to_long(valid_gt)
    return long.replace({"diagnosis": {"BCC": "UNK", "AKIEC": "UNK", "DF": "UNK", "VASC": "UNK"}})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "Data" / "Processed CSV's"))
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    train_2020, test_2020 = transform_2020(raw["2020_train"], raw["2020_test"], raw["2020_duplicates"])
    train_2019, _ = transform_2019(raw["2019_train_GT"], raw["2019_train_MD"], raw["2019_test_MD"])
    valid_2018 = transform_2018(raw["2018_valid_GT"])

    cols = ["image", "sex", "age_approx", "anatom_site_general", "diagnosis"]
    # PD = Patient Demographic  (DataFrame.append was removed in pandas 2 -> pd.concat)
    train_pd = pd.concat([train_2020[cols], train_2019[cols]], ignore_index=True)
    train_9 = pd.concat([train_2020[["image", "diagnosis"]], train_2019[["image", "diagnosis"]]],
                        ignore_index=True)
    train_4 = train_9.replace({"diagnosis": {k: "UNK" for k in ["BCC", "AK", "SCC", "VASC", "DF"]}})

    # Only the 2020 test set is used (no cropped images exist for the 2019 test set)
    test_pd = test_2020[["image", "sex", "age_approx", "anatom_site_general"]]
    test_no_pd = test_2020[["image"]]

    # Drop a corrupted image
    bad = "ISIC_0066580"
    train_pd, train_9, train_4 = (d[d["image"] != bad].reset_index(drop=True)
                                  for d in (train_pd, train_9, train_4))

    outputs = {
        "test_2020_withPateintDetail.csv": test_pd,
        "test_2020_no_PateintDetail.csv": test_no_pd,
        "train_2020_and_2019_withPateintDetail_9_labels.csv": train_pd,
        "train_2020_and_2019_with_9_Labels.csv": train_9,
        "train_2020_and_2019_with_4_Labels.csv": train_4,
        "valid_2018_noPateintDetail.csv": valid_2018,
    }
    for name, df in outputs.items():
        df.to_csv(out / name, header=True, index=False)
        print(f"saved {name:55s} {df.shape}")
    print("\n9-label class counts:\n", train_9["diagnosis"].value_counts().to_string())


if __name__ == "__main__":
    main()
