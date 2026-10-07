import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("advertising.csv")
X, y = df[["TV", "Radio", "Newspaper"]], df["Sales"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear baseline vs polynomial (degree 2)
lin = LinearRegression().fit(X_tr, y_tr)
print("Linear     R2:", round(r2_score(y_te, lin.predict(X_te)), 4))

for d in (2, 3):
    m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
    p = m.predict(X_te)
    print(f"Poly deg {d} R2:", round(r2_score(y_te, p), 4), "RMSE:", round(mean_squared_error(y_te, p) ** 0.5, 4))

model = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
joblib.dump(model, "poly_model.pkl")
print("Model saved: poly_model.pkl")
