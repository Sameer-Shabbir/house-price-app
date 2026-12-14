"""Train a regression model on the California Housing dataset and save it.

Run this once before starting the API (the Dockerfile does it at build time).
"""
from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"

# Column order the API must send features in
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def main() -> None:
    data = fetch_california_housing(as_frame=True)
    X = data.data[FEATURES]
    y = data.target  # median house value in units of $100,000

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100, max_depth=15, n_jobs=-1, random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"Model: {type(model).__name__}")
    print(f"R2:  {r2_score(y_test, preds):.3f}")
    print(f"MAE: ${mean_absolute_error(y_test, preds) * 100_000:,.0f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH, compress=3)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
