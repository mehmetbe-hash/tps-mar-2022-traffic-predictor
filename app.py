from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="TPS Mar 2022 - Congestion Predictor",
    page_icon="🚦",
    layout="centered",
)

MODEL_PATH = Path("catboost_congestion.pkl")

DIRECTIONS = ["EB", "NB", "SB", "WB", "NE", "SW", "NW", "SE"]
DROP_FIRST_DIRECTIONS = DIRECTIONS[1:]  # Matches pd.get_dummies(..., drop_first=True)


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def get_expected_columns(model) -> list[str]:
    names = getattr(model, "feature_names_", None)
    if names:
        return list(names)
    return [
        "x",
        "y",
        "day",
        "month",
        "hour",
        "minute",
        "week_day",
    ] + [f"direction_{d}" for d in DROP_FIRST_DIRECTIONS]


def build_feature_row(
    model,
    x: int,
    y: int,
    direction: str,
    day: int,
    month: int,
    hour: int,
    minute: int,
    week_day: int,
) -> pd.DataFrame:
    row = {
        "x": float(x),
        "y": float(y),
        "day": float(day),
        "month": float(month),
        "hour": float(hour),
        "minute": float(minute),
        "week_day": float(week_day),
    }
    for d in DROP_FIRST_DIRECTIONS:
        row[f"direction_{d}"] = 1.0 if direction == d else 0.0

    expected_cols = get_expected_columns(model)
    for col in expected_cols:
        row.setdefault(col, 0.0)

    df = pd.DataFrame([row])
    return df[expected_cols]


st.title("Tabular Playground Series - Mar 2022")
st.caption("Traffic Congestion Prediction with `CatBoostRegressor` (19 features)")

model = load_model(MODEL_PATH)
if model is None:
    st.error(
        f"`{MODEL_PATH}` bulunamadı. Lütfen `catboost_congestion.pkl` dosyasını `app.py` ile aynı klasöre koy."
    )
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        x = st.number_input("x", min_value=0, max_value=10, value=0, step=1)
        y = st.number_input("y", min_value=0, max_value=10, value=0, step=1)
        direction = st.selectbox("direction", options=DIRECTIONS, index=0)
        week_day = st.selectbox(
            "week_day (0=Mon ... 6=Sun)", options=list(range(7)), index=0
        )
    with col2:
        month = st.number_input("month", min_value=1, max_value=12, value=10, step=1)
        day = st.number_input("day", min_value=1, max_value=31, value=7, step=1)
        hour = st.number_input("hour", min_value=0, max_value=23, value=12, step=1)
        minute = st.selectbox("minute", options=[0, 20, 40], index=0)

    submitted = st.form_submit_button("Predict Congestion")

if submitted:
    features_df = build_feature_row(
        model=model,
        x=x,
        y=y,
        direction=direction,
        day=day,
        month=month,
        hour=hour,
        minute=minute,
        week_day=week_day,
    )
    pred = float(np.squeeze(model.predict(features_df)))
    st.metric("Predicted Congestion", f"{pred:.2f}")

with st.expander("Model Comparison (Validation Reference)"):
    comp_df = pd.DataFrame(
        {
            "Model": [
                "RandomForestRegressor (18 feat)",
                "CatBoostRegressor (19 feat)",
                "CatBoostRegressor (18 feat)",
                "XGBRegressor (18 feat)",
                "ExtraTreesRegressor (18 feat)",
                "GradientBoostingRegressor (18 feat)",
                "LinearRegression (18 feat)",
            ],
            "R2": [0.7028, 0.7016, 0.7010, 0.6967, 0.6501, 0.4533, 0.1975],
            "RMSE": [9.1471, 9.1659, 9.1749, 9.2408, 9.9244, 12.4052, 15.0301],
            "MAE": [6.2449, 6.5286, 6.5385, 6.6174, 6.6375, 9.6249, 12.0994],
            "Notes": [
                "Best Val MAE (OOM after minute)",
                "Saved Model (catboost_congestion.pkl)",
                "Baseline Comparison",
                "Baseline Comparison",
                "Baseline Comparison",
                "Baseline Comparison",
                "Linear Baseline",
            ],
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)