import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

data = fetch_california_housing()
Xtr, Xte, ytr, yte = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=50,
    max_depth=12, random_state=42, n_jobs=1)
model.fit(Xtr, ytr)

print("R2:", model.score(Xte, yte))
print("MAE USD:", mean_absolute_error(yte,
    model.predict(Xte)) * 100000)

joblib.dump(model, "house_model.pkl")
