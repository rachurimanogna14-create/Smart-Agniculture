import numpy as np
from sklearn.pipeline import Pipeline

from src.data_generation import generate_dataset
from src.model import get_candidate_models
from src.preprocessing import build_preprocessor, clean_data


def test_get_candidate_models_returns_dict():
    models = get_candidate_models()
    assert isinstance(models, dict)
    assert len(models) >= 2
    assert "RandomForest" in models


def test_pipeline_trains_and_predicts_smoke():
    df = generate_dataset(n_samples=300, seed=5)
    df = clean_data(df)

    feature_cols = [c for c in df.columns if c != "yield_kg_per_hectare"]
    X = df[feature_cols]
    y = df["yield_kg_per_hectare"]

    preprocessor = build_preprocessor()
    model = get_candidate_models()["RandomForest"]
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    pipeline.fit(X, y)
    preds = pipeline.predict(X.iloc[:10])

    assert len(preds) == 10
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0)
