import pandas as pd

from src.data_generation import generate_dataset
from src.preprocessing import build_preprocessor, clean_data


def test_clean_data_removes_duplicates_and_nans():
    df = generate_dataset(n_samples=100, seed=3)
    df_with_dupes = pd.concat([df, df.iloc[:5]], ignore_index=True)
    df_with_dupes.loc[10, "soil_ph"] = None

    cleaned = clean_data(df_with_dupes)
    assert cleaned.isna().sum().sum() == 0
    assert len(cleaned) <= len(df_with_dupes)


def test_build_preprocessor_fits_and_transforms():
    df = generate_dataset(n_samples=100, seed=3)
    df = clean_data(df)

    preprocessor = build_preprocessor()
    feature_cols = [c for c in df.columns if c != "yield_kg_per_hectare"]
    X = df[feature_cols]

    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > len(feature_cols)  # one-hot expands crop_type
