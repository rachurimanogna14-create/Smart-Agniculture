# 🌾 OptiCrop — Smart Agricultural Production Optimization Engine

OptiCrop is an end-to-end AI/ML system that **predicts crop yield** from soil,
weather, and farm-input data, and then **recommends the optimal combination
of controllable inputs** (fertilizer, irrigation, NPK dosage) that maximizes
yield (or profit) under real-world constraints.

It ships as a complete, runnable project: synthetic data generation →
preprocessing → model training/selection → an optimization engine → a REST
API → a Streamlit dashboard → tests → CI.

---

## ✨ Features

- **Synthetic agronomic data generator** — realistic soil/weather/input →
  yield relationships across 5 crop types, with tunable noise.
- **Model training pipeline** — trains & compares RandomForest,
  GradientBoosting and (optionally) XGBoost regressors, auto-selects the
  best on held-out R², and saves the fitted pipeline.
- **Optimization Engine** — given fixed environmental conditions (soil pH,
  moisture, weather), uses differential evolution (`scipy.optimize`) to find
  the input levels (fertilizer, irrigation, N-P-K) that maximize predicted
  net profit (yield revenue − input cost) subject to safe agronomic bounds.
- **FastAPI service** — `/predict` and `/optimize` endpoints for
  programmatic access.
- **Streamlit app** — interactive dashboard for farmers/agronomists to get
  yield predictions and optimized input recommendations with visual charts.
- **Tests + GitHub Actions CI** — pytest suite and a lint/test workflow.
- **Dockerfile** — containerized API deployment.

---

## 🗂️ Project Structure

```
OptiCrop/
├── README.md
├── LICENSE
├── requirements.txt
├── config.yaml
├── Dockerfile
├── .github/workflows/ci.yml
├── data/
│   └── agri_data.csv            # generated synthetic dataset
├── models/
│   ├── opticrop_model.joblib    # trained best model
│   ├── preprocessor.joblib      # fitted preprocessing pipeline
│   └── metrics.json             # evaluation metrics of trained models
├── src/
│   ├── data_generation.py       # synthetic dataset generator
│   ├── preprocessing.py         # cleaning, encoding, scaling, split
│   ├── model.py                 # candidate model definitions
│   ├── train.py                 # training / evaluation / model selection
│   ├── predict.py               # CLI prediction utility
│   ├── optimize.py              # optimization engine (recommend inputs)
│   └── utils.py                 # config/logging helpers
├── api/
│   └── main.py                  # FastAPI app (/predict, /optimize, /health)
├── app/
│   └── streamlit_app.py         # interactive dashboard
├── notebooks/
│   └── 01_EDA.ipynb             # exploratory data analysis
├── tests/
│   ├── test_data_generation.py
│   ├── test_preprocessing.py
│   └── test_model.py
└── docs/
    └── architecture.md
```

---

## 🚀 Quickstart

```bash
# 1. Clone & set up environment
git clone https://github.com/<your-username>/OptiCrop.git
cd OptiCrop
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate the synthetic dataset
python -m src.data_generation

# 3. Train models (trains RF / GB / XGBoost, picks the best, saves artifacts)
python -m src.train

# 4. Predict yield for a sample farm
python -m src.predict --crop Wheat --soil_ph 6.5 --soil_moisture 35 \
    --temperature 24 --rainfall 120 --humidity 55 --nitrogen 80 \
    --phosphorus 40 --potassium 40 --fertilizer_amount 150 \
    --irrigation_amount 300 --sunlight_hours 7.5 --area_hectares 2

# 5. Get an optimized input recommendation for a field
python -m src.optimize --crop Wheat --soil_ph 6.5 --soil_moisture 35 \
    --temperature 24 --rainfall 120 --humidity 55 --area_hectares 2

# 6. Run the API
uvicorn api.main:app --reload --port 8000
# → open http://127.0.0.1:8000/docs

# 7. Run the dashboard
streamlit run app/streamlit_app.py
```

---

## 🧠 How the Optimization Engine works

Given **fixed, uncontrollable** context for a field — crop type, soil pH,
soil moisture, temperature, rainfall, humidity, and area — the engine
searches over the **controllable** decision variables:

| Variable            | Bounds (per hectare)   |
|---------------------|-------------------------|
| Nitrogen (N)         | 0 – 150 kg/ha           |
| Phosphorus (P)       | 0 – 100 kg/ha           |
| Potassium (K)        | 0 – 100 kg/ha           |
| Fertilizer amount    | 0 – 300 kg/ha           |
| Irrigation amount    | 0 – 600 mm              |

It maximizes:

```
Net Profit = (Predicted Yield [kg/ha] × Crop Price [$/kg] × area)
             − (Input Cost of N, P, K, Fertilizer, Irrigation × area)
```

using `scipy.optimize.differential_evolution`, a global, gradient-free
optimizer well suited to the non-linear, non-convex response surface
produced by tree-based ML models. This turns a *predictive* model into a
*prescriptive* decision-support tool.

---

## 📊 Dataset

The included generator (`src/data_generation.py`) produces a fully synthetic
but agronomically-plausible dataset (default 5,000 rows) so the project runs
out-of-the-box with no external downloads. Swap in real data (e.g. from
Kaggle's "Crop Yield Prediction" datasets, ICRISAT, or your own sensor logs)
by matching the same column schema.

**Columns:** `crop_type, soil_ph, soil_moisture, temperature, rainfall,
humidity, nitrogen, phosphorus, potassium, fertilizer_amount,
irrigation_amount, sunlight_hours, area_hectares, yield_kg_per_hectare`

---

## 🧪 Testing

```bash
pytest -v
```

---

## 🐳 Docker

```bash
docker build -t opticrop-api .
docker run -p 8000:8000 opticrop-api
```

---

## 🛣️ Roadmap

- [ ] Swap synthetic data for real satellite/IoT sensor feeds
- [ ] Add time-series (LSTM/Prophet) seasonal yield forecasting
- [ ] Multi-objective optimization (yield vs. water usage vs. cost)
- [ ] Model explainability (SHAP) surfaced in the dashboard
- [ ] Mobile-friendly PWA front end

---

## 📄 License

MIT — see [LICENSE](LICENSE).

## 🤝 Contributing

PRs welcome! Please open an issue first to discuss significant changes.
