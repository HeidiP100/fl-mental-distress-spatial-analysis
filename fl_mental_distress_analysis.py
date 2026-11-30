##########################################
# Heidi Pavka                            #
# hpavka@usf.edu                         #
# fl_mental_distress_analysis.py         #
# 11/29/2026                             #
# Logistic regression & Global Moran's I #
# on FL census tract distress            #
##########################################
"""Run logistic regression and Global Moran's I on Florida census tracts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor
from esda.moran import Moran
import geopandas as gpd
from libpysal.weights import Queen

# Define function to check multicollinearity across predictors
def calculate_vif(predictors: pd.DataFrame) -> pd.DataFrame:
    """Calculate VIF values for predictor columns to check multicollinearity."""
    vif_rows: list[dict[str, object]] = []
    for i, col in enumerate(predictors.columns):
        vif_val: float = float(variance_inflation_factor(predictors.values, i))
        vif_rows.append({"Feature": col, "VIF": vif_val})
    return pd.DataFrame(vif_rows)

# Load census data and extract standardized tract FIPS and numeric columns
def load_acs_csv(csv_path: str, cols_to_keep: list[str]) -> pd.DataFrame:
    """Load unzipped Census *-Data.csv file, drop label row, build TractFIPS."""
    acs_raw: pd.DataFrame = pd.read_csv(csv_path, dtype=str, low_memory=False)
    acs_clean: pd.DataFrame = acs_raw[acs_raw["GEO_ID"] != "Geography"].copy()
    acs_clean["TractFIPS"] = acs_clean["GEO_ID"].str.strip().str[-11:].str.zfill(11)
    for col in cols_to_keep:
        acs_clean[col] = pd.to_numeric(acs_clean[col], errors="coerce")
    return acs_clean[["TractFIPS"] + cols_to_keep]

def main() -> None:
    """Load FL PLACES and tract data, run logistic regression, and compute Moran's I."""
    # File paths and column names for datasets
    places_csv: str = "places_fl_clean.csv"
    tract_shp: str = "tl_2026_12_tract.shp"
    tract_id_col: str = "TractFIPS"
    target_col: str = "MHLTH_CrudePrev"

    # File paths for ACS 2024 5-year *-Data.csv files
    dp04_csv: str = "ACSDP5Y2024.DP04-Data.csv"
    s0101_csv: str = "ACSST5Y2024.S0101-Data.csv"
    s1701_csv: str = "ACSST5Y2024.S1701-Data.csv"
    s2301_csv: str = "ACSST5Y2024.S2301-Data.csv"
    s1501_csv: str = "ACSST5Y2024.S1501-Data.csv"

    features: list[str] = [
        "poverty_rate",
        "housing_cost_burden",
        "unemployment_rate",
        "pct_high_school_edu",
        "median_age",
    ]

    # Load dataset and use Florida census tracts
    df: pd.DataFrame = pd.read_csv(
        places_csv, dtype={tract_id_col: str, "CountyFIPS": str}, low_memory=False
    )
    print("CSV columns:", df.columns.tolist())

    if "StateAbbr" in df.columns:
        fl_df: pd.DataFrame = df[df["StateAbbr"] == "FL"].copy()
    else:
        fl_df = df.copy()

    fl_df[tract_id_col] = fl_df[tract_id_col].astype(str).str.strip().str.zfill(11)
    fl_df[target_col] = pd.to_numeric(fl_df[target_col], errors="coerce")

    # Load ACS CSVs, compute predictors, and merge to fl_df
    dp04_df: pd.DataFrame = load_acs_csv(dp04_csv, ["DP04_0141PE", "DP04_0142PE"])
    # Combine both cost-burdened percentage columns into one measure and fill missing values before summing
    dp04_df["housing_cost_burden"] = (
        dp04_df["DP04_0141PE"].fillna(0.0) + dp04_df["DP04_0142PE"].fillna(0.0)
    )

    s0101_df: pd.DataFrame = load_acs_csv(s0101_csv, ["S0101_C01_032E"]).rename(
        columns={"S0101_C01_032E": "median_age"}
    )
    s1701_df: pd.DataFrame = load_acs_csv(s1701_csv, ["S1701_C03_001E"]).rename(
        columns={"S1701_C03_001E": "poverty_rate"}
    )
    s2301_df: pd.DataFrame = load_acs_csv(s2301_csv, ["S2301_C04_001E"]).rename(
        columns={"S2301_C04_001E": "unemployment_rate"}
    )
    s1501_df: pd.DataFrame = load_acs_csv(s1501_csv, ["S1501_C02_014E"]).rename(
        columns={"S1501_C02_014E": "pct_high_school_edu"}
    )

    # Keep only census tracts that appear in all five ACS tables
    acs_merged: pd.DataFrame = (
        dp04_df[[tract_id_col, "housing_cost_burden"]]
        .merge(s0101_df[[tract_id_col, "median_age"]], on=tract_id_col, how="inner")
        .merge(s1701_df[[tract_id_col, "poverty_rate"]], on=tract_id_col, how="inner")
        .merge(s2301_df[[tract_id_col, "unemployment_rate"]], on=tract_id_col, how="inner")
        .merge(s1501_df[[tract_id_col, "pct_high_school_edu"]], on=tract_id_col, how="inner")
    )
    fl_df = fl_df.merge(acs_merged, on=tract_id_col, how="inner")

    # Drop rows with suppressed values
    available_features: list[str] = [col for col in features if col in fl_df.columns]
    if len(available_features) < len(features):
        missing_features: list[str] = [
            col for col in features if col not in fl_df.columns
        ]
        print("Missing features:", missing_features)
    df_clean: pd.DataFrame = fl_df[[tract_id_col, target_col] + available_features].dropna().copy()

    # Binary target: 1 if or above 75th percentile (top 25%) mental distress, else 0
    # Flag tracts at of above the 75th percentile as high frequent mental distress (1) vs. lower (0)
    q75: float = float(df_clean[target_col].quantile(0.75))
    df_clean["high_fmd"] = (df_clean[target_col] >= q75).astype(int)

    # Logistic regression
    if len(available_features) == len(features):
        X: pd.DataFrame = df_clean[features].copy()
        y: pd.Series = df_clean["high_fmd"].copy()

        # Check VIF (above 5 is high multicollinearity)
        vif_df: pd.DataFrame = calculate_vif(X)
        print(vif_df)

        # 80/20 Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=67
        )

        # Initialize and fit logistic regression model
        model = LogisticRegression(solver="lbfgs", max_iter=1000)
        model.fit(X_train, y_train)

        # Predict probabilities
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Odds ratios
        odds_ratios: np.ndarray = np.exp(model.coef_[0])
        or_df: pd.DataFrame = pd.DataFrame({"Feature": X.columns, "Odds_Ratio": odds_ratios})
        print(or_df)

        # Accuracy + classification report and ROC-AUC
        accuracy: float = float(accuracy_score(y_test, y_pred))
        print(f"Model Accuracy: {accuracy:.2%}")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

        # Confusion matrix plot
        cm: np.ndarray = confusion_matrix(y_test, y_pred)
        disp: ConfusionMatrixDisplay = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=model.classes_
        )
        disp.plot()
        plt.show()

    # Spatial autocorrelation (Moran's I)
    gdf: gpd.GeoDataFrame = gpd.read_file(tract_shp)

    # Standardize 11-digit tract IDs and join shapefile with cleaned PLACES data
    gdf[tract_id_col] = gdf["GEOID"].astype(str).str.strip().str.zfill(11)
    spatial_df: gpd.GeoDataFrame = gdf.merge(df_clean, on=tract_id_col, how="inner")

    # Standardize Queen contiguity spatial weights
    w: Queen = Queen.from_dataframe(spatial_df, use_index=False)
    # Row-standardize weights so each tract's neighbors sum to 1
    w.transform = "r"

    # Compute Moran's I
    mi: Moran = Moran(spatial_df[target_col], w)
    print(f"Moran's I: {mi.I:.4f}")
    print(f"p-value: {mi.p_sim:.4f}")

    # Save a Florida tract map of high frequent mental distress
    ax = spatial_df.plot(column="high_fmd", legend=True, figsize=(6, 6))
    ax.set_title("High Frequent Mental Distress in Florida Tracts")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("fl_fmd_map.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    main()

