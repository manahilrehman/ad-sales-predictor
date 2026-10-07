import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import streamlit as st, pandas as pd, numpy as np, joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Ad Sales Predictor", page_icon="📈", layout="wide")
st.title("📈 Advertising Sales Predictor")
st.caption("Polynomial Regression (degree 2) on the Advertising dataset – captures diminishing returns.")

model = joblib.load("poly_model.pkl")
df = pd.read_csv("advertising.csv")

st.sidebar.header("Enter Ad Budgets")
tv = st.sidebar.slider("TV", 0.0, 300.0, 150.0)
radio = st.sidebar.slider("Radio", 0.0, 50.0, 25.0)
news = st.sidebar.slider("Newspaper", 0.0, 115.0, 30.0)

pred = model.predict(pd.DataFrame([[tv, radio, news]], columns=["TV", "Radio", "Newspaper"]))[0]
c1, c2 = st.columns(2)
c1.metric("Predicted Sales", f"{pred:.2f}")
c2.metric("Total Budget", f"{tv + radio + news:.1f}")

st.subheader("Diminishing returns: vary one channel, keep others fixed")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, col, rng, fixed in zip(axes, ["TV", "Radio", "Newspaper"], [300, 50, 115], [tv, radio, news]):
    xs = np.linspace(0, rng, 100)
    base = {"TV": tv, "Radio": radio, "Newspaper": news}
    grid = pd.DataFrame({c: (xs if c == col else base[c]) for c in ["TV", "Radio", "Newspaper"]})
    ax.plot(xs, model.predict(grid), color="tab:green")
    ax.scatter(fixed, pred, color="red", zorder=5, label="Your input")
    ax.set_xlabel(f"{col} budget"); ax.set_ylabel("Sales"); ax.legend()
st.pyplot(fig)

with st.expander("View dataset"):
    st.dataframe(df)
