import pandas as pd

from src.data_generation import CROP_PROFILES, generate_dataset


def test_generate_dataset_shape():
    df = generate_dataset(n_samples=200, seed=1)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 200


def test_generate_dataset_columns():
    df = generate_dataset(n_samples=50, seed=1)
    expected_cols = {
        "crop_type", "soil_ph", "soil_moisture", "temperature", "rainfall",
        "humidity", "nitrogen", "phosphorus", "potassium", "fertilizer_amount",
        "irrigation_amount", "sunlight_hours", "area_hectares", "yield_kg_per_hectare",
    }
    assert expected_cols.issubset(set(df.columns))


def test_generate_dataset_crop_values_valid():
    df = generate_dataset(n_samples=200, seed=1)
    assert set(df["crop_type"].unique()).issubset(set(CROP_PROFILES.keys()))


def test_generate_dataset_yield_non_negative():
    df = generate_dataset(n_samples=200, seed=1)
    assert (df["yield_kg_per_hectare"] >= 0).all()


def test_generate_dataset_reproducible_with_seed():
    df1 = generate_dataset(n_samples=100, seed=7)
    df2 = generate_dataset(n_samples=100, seed=7)
    pd.testing.assert_frame_equal(df1, df2)
