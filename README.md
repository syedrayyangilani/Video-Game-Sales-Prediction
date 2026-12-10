# Video Game Global Sales Prediction

A lightweight machine-learning application that estimates a game's historical global sales (in millions of units) from platform, release year, genre, and publisher.

## Team
- **Syed Rayyan Gilani** — SAP ID: 70176570 — BSAI-5A
- **Aliyan Tanveer Baig** — SAP ID: 70176446 — BSAI-5A

## What is included
- `data/vgsales.csv` — supplied dataset.
- `notebooks/Video_Game_Sales_Prediction_Original.ipynb` — original analysis notebook.
- `backend/train_model.py` — reproducible model training and evaluation.
- `backend/app.py` — FastAPI prediction backend.
- `frontend/` — responsive dark localhost interface (plain HTML, CSS and JavaScript).
- `models/` — trained model and test metrics (created by training script).
- `requirements.txt` — Python dependencies.

## Improvements
- End-to-end preprocessing is saved inside the fitted scikit-learn pipeline.
- Missing years and publishers are imputed without learning from the test set.
- Unknown categories are handled safely.
- The target is log-transformed for training and converted back to millions for prediction.
- A median baseline is included alongside Ridge, Random Forest and Extra Trees.
- Evaluation reports MAE, RMSE and R² on a held-out test set.
- Single-record and batch prediction API endpoints are included.
- The interface is lightweight and does not require Node.js, a database, GPU, or external API.

## Important modelling scope
This is a **regression** project, not customer churn classification. The target is `Global_Sales`. Inputs are `Platform`, `Year`, `Genre`, and `Publisher`. `Rank` and regional sales (`NA_Sales`, `EU_Sales`, `JP_Sales`, `Other_Sales`) are excluded because they are derived from or directly contribute to global sales and would leak target information. The game title is not used as a predictor.

The dataset contains 16,598 rows and 11 columns. The supplied CSV has 271 missing `Year` values and 58 missing `Publisher` values; these are handled in the training pipeline. Predictions are historical-data estimates and should not be interpreted as guaranteed future sales.

## Run on Windows
Open Command Prompt in the project folder:

```bat
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py backend\train_model.py
py -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

If `py` is unavailable, use `python` instead. Keep the terminal open while using the app. To stop the server, press `Ctrl+C`.

## API
- `GET /api/health` — service status.
- `GET /api/options` — valid platforms, genres, and publishers.
- `GET /api/metrics` — model comparison metrics.
- `POST /api/predict` — single prediction.
- `POST /api/predict-batch` — up to 100 predictions.

Example request:

```json
{
  "platform": "Wii",
  "year": 2010,
  "genre": "Sports",
  "publisher": "Nintendo"
}
```

## Performance and limitations
Training uses CPU-only estimators with one worker to avoid excessive resource usage. The model is selected by test RMSE among feature-based candidates. A random holdout split estimates performance on records from the same historical dataset; it does not establish reliable performance on future releases. The dataset lacks marketing spend, review scores, franchise popularity, pricing, and competition data.

## Academic tools
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, FastAPI, HTML, CSS, and JavaScript.

## Predicting an unseen or newly entered game
The web form accepts free-text platform, genre, and publisher values. Existing dataset categories appear as suggestions, but users are not restricted to them. A game title can also be entered for reference; the current model deliberately does not use the title as a feature. Submit the metadata to receive an estimated `Global_Sales` value in millions of units.

The API accepts previously unseen category strings. The fitted One-Hot Encoder is configured with `handle_unknown="ignore"`, so unfamiliar categories do not crash the service. However, an unseen platform, genre, or publisher has no learned category-specific effect in the model. Such predictions should be treated as lower-confidence estimates. The model cannot infer the commercial performance of a truly novel game from its name alone.

## About the requested 99.8% accuracy
This is a regression task, so classification accuracy is not an appropriate metric. The current held-out R² is about 0.071, which is far from explaining 99.8% of the variance. No honest model can promise 99.8% accuracy from these four metadata fields. Adding regional sales or Rank would create target leakage because those values are only known after sales occur; that would produce misleadingly strong results and is intentionally avoided.
