import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

data = fetch_california_housing()
Xtr, Xte, ytr, yte = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=50,
    max_depth=5, random_state=42)
model.fit(Xtr, ytr)

print("R2:", model.score(Xte, yte))
print("MAE USD:", mean_absolute_error(yte,
    model.predict(Xte)) * 100000)

joblib.dump(model, "house_model.pkl")
