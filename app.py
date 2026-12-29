"""Streamlit app: estimate the asking price of a used car in Sri Lanka."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor, Pool

from features import CATEGORICAL, FEATURES, add_features, from_target

HERE = Path(__file__).parent
LABELS = {
    "brand": "Brand", "model": "Model", "series": "Model family", "gear": "Gearbox", "fuel": "Fuel",
    "town": "Town", "leasing": "Lease status", "age": "Age", "engine_cc": "Engine size",
    "ac": "Air conditioning", "power_steering": "Power steering", "power_mirror": "Power mirrors",
    "power_window": "Power windows", "equipment_count": "Amount of equipment",
}

st.set_page_config(page_title="Sri Lanka car price estimator", page_icon="🚗")


@st.cache_resource  # load once, not on every interaction
def load():
    model = CatBoostRegressor()
    model.load_model(HERE / "model" / "car_price.cbm")
    metadata = json.loads((HERE / "model" / "metadata.json").read_text())
    return model, metadata


def rupees(lakhs: float) -> str:
    return f"Rs {round(lakhs * 100_000, -4):,.0f}"


model, meta = load()
catalog = meta["catalog"]

st.title("Sri Lanka car price estimator")
st.write("Enter a car's details to see what similar cars were advertised for on ikman.lk and Riyasewana.")

# Brand and model are outside the form so the other fields can update when they change
left, right = st.columns(2)
brands = sorted(catalog)
brand = left.selectbox("Brand", brands, index=brands.index("TOYOTA"))
names = sorted(catalog[brand], key=lambda n: -catalog[brand][n]["adverts"])  # most common first
name = right.selectbox("Model", names)
usual = catalog[brand][name]

# The key includes the car, so choosing another car resets the fields to its usual values
key = f"{brand}-{name}"
with st.form("car"):
    left, right = st.columns(2)
    year = left.number_input("Year of manufacture", 1980, 2024, usual["year"], key=f"year-{key}")
    fuel = right.selectbox("Fuel", meta["fuels"], index=meta["fuels"].index(usual["fuel"]), key=f"fuel-{key}")
    engine = left.number_input("Engine size (cc)", 550, 5000, max(550, usual["engine_cc"]), step=50,
                               key=f"engine-{key}", help="Ignored for electric cars.")
    gears = ["Automatic", "Manual"]
    gear = right.selectbox("Gearbox", gears, index=gears.index(usual["gear"]), key=f"gear-{key}")
    town = left.selectbox("Town", meta["towns"], index=meta["towns"].index("Colombo"))
    lease = right.selectbox("Lease", ["No Leasing", "Ongoing Lease"],
                            format_func={"No Leasing": "No lease", "Ongoing Lease": "Lease still being paid"}.get)
    equipment = st.multiselect("Equipment", ["ac", "power_steering", "power_mirror", "power_window"],
                               default=["ac", "power_steering", "power_mirror", "power_window"],
                               format_func=LABELS.get)
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    car = pd.DataFrame([{
        "brand": brand, "model": name, "year": year, "engine_cc": engine, "gear": gear, "fuel": fuel,
        "town": town, "leasing": lease,
        **{item: int(item in equipment) for item in ["ac", "power_steering", "power_mirror", "power_window"]},
    }])
    row = add_features(car)  # same code as training
    log_price = float(model.predict(row)[0])
    low, high = from_target(log_price + meta["range_low"]), from_target(log_price + meta["range_high"])

    st.metric("Estimated asking price", rupees(from_target(log_price)))
    st.write(f"Likely range: **{rupees(low)} to {rupees(high)}**. "
             f"In testing, {meta['coverage']:.0%} of cars were advertised within this range.")

    if usual["adverts"] < 5:
        st.warning(f"Only {usual['adverts']} advert(s) for this exact model were in the data, so treat this as a rough guide.")
    if not usual["year_min"] - 2 <= year <= usual["year_max"] + 2:
        st.warning(f"The data only has this model from {usual['year_min']} to {usual['year_max']}. "
                   "The estimate for this year is a guess beyond that.")

    st.subheader("What moved the price")
    shap = model.get_feature_importance(Pool(row, cat_features=CATEGORICAL), type="ShapValues")[0][:-1]
    # The model works in log prices, so exp() turns each contribution into a percentage
    effects = pd.DataFrame({"Feature": [LABELS[f] for f in FEATURES], "Effect (%)": 100 * (np.exp(shap) - 1)})
    effects = effects.reindex(effects["Effect (%)"].abs().sort_values(ascending=False).index).head(6)
    st.bar_chart(effects, x="Feature", y="Effect (%)", horizontal=True, sort=False)
    st.caption("Compared with an average car in the data. Bars to the right raise the price; bars to the left lower it.")

with st.expander("About this estimate"):
    st.write(
        f"A CatBoost model trained on {meta['train_rows']:,} adverts and tested on {meta['test_rows']:,} others. "
        f"Its typical (median) error was {meta['test']['Median error (%)']:.1f}%.\n\n"
        "The adverts are from December 2024 to February 2025, so prices may have changed since. "
        "They are asking prices, not final sale prices. Mileage, accident history and condition are not included, "
        "because the dataset has no reliable values for them.")
