"""Cleaning and feature engineering shared by the notebook and the app.

Both import this file, so the app prepares inputs exactly as training did.
"""
import numpy as np
import pandas as pd

REFERENCE_YEAR = 2025   # the adverts were collected Dec 2024 - Feb 2025
RUPEES_PER_LAKH = 100_000

CATEGORICAL = ["brand", "model", "series", "gear", "fuel", "town", "leasing"]
NUMERIC = ["age", "engine_cc", "ac", "power_steering", "power_mirror",
           "power_window", "equipment_count"]
FEATURES = CATEGORICAL + NUMERIC   # the model depends on this order

RENAME = {
    "Brand": "brand", "Model": "model", "YOM": "year", "Engine (cc)": "engine_cc",
    "Gear": "gear", "Fuel Type": "fuel", "Millage(KM)": "mileage", "Town": "town",
    "Date": "date", "Leasing": "leasing", "Condition": "condition",
    "AIR CONDITION": "ac", "POWER STEERING": "power_steering",
    "POWER MIRROR": "power_mirror", "POWER WINDOW": "power_window", "Price": "price",
}
EQUIPMENT = ["ac", "power_steering", "power_mirror", "power_window"]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the cleaned adverts and a log of the row count after each step."""
    log = [("Raw file", len(raw), "Original dataset CSV")]

    # Column names and types
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    df = df.rename(columns=RENAME)
    for col in ["brand", "model"]:
        df[col] = df[col].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    df["town"] = df["town"].str.strip()
    df["date"] = pd.to_datetime(df["date"])
    for col in EQUIPMENT:
        df[col] = (df[col] == "Available").astype(int)

    # Mileage is exactly 11,000 x age in every row, so it holds no information.
    # Condition says NEW for many cars from the 1980s and 1990s, so it is unreliable.
    df = df.drop(columns=["mileage", "condition"])
    log.append(("Drop index, mileage and condition columns", len(df), "Columns only, no rows lost"))

    # The same car re-advertised on another date is one car: keep the newest advert
    same_car = [c for c in df.columns if c != "date"]
    df = df.sort_values("date", kind="stable").drop_duplicates(subset=same_car, keep="last")
    log.append(("Remove repeated adverts", len(df), "Identical apart from the date"))

    # People advertise round prices. Values such as Rs 11,559,375 look like averages
    # filled in by the dataset's publisher, so they are not real asking prices.
    rupees = (df["price"] * RUPEES_PER_LAKH).round(2)
    remainder = rupees % 500
    df = df[(remainder < 1) | (remainder > 499)]
    log.append(("Remove prices that look calculated", len(df), "Not a multiple of Rs 500"))

    # Vintage cars are priced as collectors' items, which is a different problem
    df = df[df["year"] >= 1980]
    log.append(("Keep cars made in 1980 or later", len(df), "Vintage cars are out of scope"))

    # Two Lexus cars are filed under Toyota
    df.loc[df["model"].str.startswith("LEXUS"), "brand"] = "LEXUS"
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["Step", "Rows left", "Note"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned adverts, or one row of app input, into model features."""
    out = df.copy()
    out["age"] = REFERENCE_YEAR - out["year"]
    # First word of the model: groups WAGON R, WAGON R FX and WAGON R STINGRAY,
    # which helps with models that have only one or two adverts
    out["series"] = out["model"].str.split().str[0]
    out["equipment_count"] = out[EQUIPMENT].sum(axis=1)
    # An electric car has no engine capacity; the file still lists one
    out["engine_cc"] = out["engine_cc"].astype(float).mask(out["fuel"] == "Electric")
    for col in CATEGORICAL:
        out[col] = out[col].astype(str)
    return out[FEATURES]


def to_target(price_lakhs):
    """Log scale: errors become relative, so luxury cars do not dominate."""
    return np.log(price_lakhs)


def from_target(log_price):
    return np.exp(log_price)


def same_car_groups(df: pd.DataFrame) -> pd.Series:
    """Adverts with the same specification and price share a group.

    They are probably the same car re-posted from another town, so a group must
    never be split between training and test data.
    """
    keys = ["brand", "model", "year", "engine_cc", "gear", "fuel", "price"]
    return df.groupby(keys, dropna=False).ngroup()
