"""Shared data preparation, model pipelines, evaluation, and artifact utilities.

Keep this module beside app.py and restaurant_predict.ipynb. Both entry points use
these functions so feature engineering and evaluation stay consistent.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
TARGET_COL = "Aggregate rating"
NUMERIC_FEATURES = [
    "Average Cost for two", "Price range", "Votes", "Latitude", "Longitude",
    "Number of Cuisines",
]
CATEGORICAL_FEATURES = [
    "City", "Country Code", "Has Table booking", "Has Online delivery",
]
CUISINE_FEATURES = ["Cuisines"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + CUISINE_FEATURES
MODEL_NUMERIC_FEATURES = [
    "Relative Cost" if col == "Average Cost for two" else col
    for col in NUMERIC_FEATURES
]
ENGINEERED_FEATURES = ["Log Votes", "Log Relative Cost"]
BASE_MODEL_NUMERIC_FEATURES = MODEL_NUMERIC_FEATURES.copy()
MODEL_NUMERIC_FEATURES += ENGINEERED_FEATURES
ARTIFACT_VERSION = 8
COVERAGE_LEVELS = (0.80, 0.90, 0.95)

REQUIRED_COLUMNS = [
    "Restaurant ID", "Restaurant Name", "Country Code", "City", "Address",
    "Locality", "Locality Verbose", "Longitude", "Latitude", "Cuisines",
    "Average Cost for two", "Currency", "Has Table booking",
    "Has Online delivery", "Is delivering now", "Switch to order menu",
    "Price range", "Aggregate rating", "Rating color", "Rating text", "Votes",
]


def validate_columns(df: pd.DataFrame, required: list[str] | None = None) -> None:
    missing = [c for c in (required or REQUIRED_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))


def preprocess_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw records and engineer features, identically for app and notebook.

    Unrated records are excluded. Zero coordinates and zero costs are treated as
    placeholders. Location statistics are learned later, inside each fitted pipeline.
    """
    df = raw_df.copy()
    validate_columns(df, ["Country Code", "City", "Latitude", "Longitude",
                          "Cuisines", "Average Cost for two", TARGET_COL,
                          "Price range", "Votes", "Has Table booking",
                          "Has Online delivery"])
    df["Cuisines"] = df["Cuisines"].astype("string")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df[df[TARGET_COL].notna() & (df[TARGET_COL] > 0)].copy()

    for col in ["Latitude", "Longitude", "Average Cost for two", "Price range", "Votes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    placeholder_coords = df["Latitude"].eq(0) | df["Longitude"].eq(0)
    df.loc[placeholder_coords, ["Latitude", "Longitude"]] = np.nan
    df.loc[df["Average Cost for two"].eq(0), "Average Cost for two"] = np.nan

    df["Number of Cuisines"] = pd.to_numeric(df["Cuisines"].str.split(", ").str.len()).astype("float64")
    return df


def get_features_target(processed_df: pd.DataFrame):
    """Return model matrix and target with canonical column ordering/types."""
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in processed_df.columns]
    if missing:
        raise ValueError("Processed data is missing modeling columns: " + ", ".join(missing))
    X = processed_df[FEATURE_COLS].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    y = pd.to_numeric(processed_df[TARGET_COL], errors="coerce")
    valid = y.notna()
    return X.loc[valid].copy(), y.loc[valid].copy()


class CuisineEncoder(TransformerMixin, BaseEstimator):
    """Learn individual cuisine indicators from training rows only."""

    @staticmethod
    def parse_cuisines(X):
        return [sorted({c.strip().casefold() for c in str(v).split(",") if c.strip()})
                if pd.notna(v) else [] for v in X.iloc[:, 0]]

    def fit(self, X, y=None):
        self.encoder_ = MultiLabelBinarizer(sparse_output=True)
        self.encoder_.fit(self.parse_cuisines(X))
        self.known_cuisines_ = set(self.encoder_.classes_)
        return self

    def transform(self, X):
        return self.encoder_.transform([[c for c in row if c in self.known_cuisines_]
                                        for row in self.parse_cuisines(X)])

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"Cuisine_{c}" for c in self.encoder_.classes_], dtype=object)


class RestaurantFeatureEngineer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        for source, target in [("Votes", "Log Votes"), ("Relative Cost", "Log Relative Cost")]:
            values = pd.to_numeric(result[source], errors="coerce")
            result[target] = np.log1p(values.where(np.isfinite(values) & (values >= 0)))
        return result


def build_preprocessor(use_engineered=True) -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, MODEL_NUMERIC_FEATURES if use_engineered else BASE_MODEL_NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("cuisine", CuisineEncoder(), CUISINE_FEATURES),
    ], remainder="drop")


def get_candidate_estimators() -> dict[str, Any]:
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=5),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBRegressor
        estimators["XGBoost"] = XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, objective="reg:squarederror",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    except ImportError:
        pass
    return estimators


class CountryCostNormalizer(TransformerMixin, BaseEstimator):
    """Learn country median costs only from the current training partition."""

    def fit(self, X, y=None):
        cost = pd.to_numeric(X["Average Cost for two"], errors="coerce")
        valid = cost.notna() & np.isfinite(cost) & (cost > 0)
        observed = X.loc[valid, ["Country Code"]].copy()
        observed["Average Cost for two"] = cost.loc[valid]
        self.country_medians_ = observed.groupby("Country Code")["Average Cost for two"].median()
        return self

    def transform(self, X):
        result = X.copy()
        cost = pd.to_numeric(result["Average Cost for two"], errors="coerce")
        cost = cost.where(np.isfinite(cost) & (cost > 0))
        median = result["Country Code"].map(self.country_medians_)
        result["Relative Cost"] = cost / median.where(median > 0)
        return result


class CityLocation(TransformerMixin, BaseEstimator):
    """Learn representative locations from the current training partition."""

    columns = ["Latitude", "Longitude"]

    def fit(self, X, y=None):
        observed = X.dropna(subset=self.columns)
        self.cities_ = observed.groupby(["Country Code", "City"])[self.columns].median()
        self.countries_ = observed.groupby("Country Code")[self.columns].median()
        self.global_ = observed[self.columns].median()
        return self

    def transform(self, X):
        result = X.copy()
        keys = pd.MultiIndex.from_frame(X[["Country Code", "City"]])
        city = self.cities_.reindex(keys).set_axis(X.index)
        country = self.countries_.reindex(X["Country Code"]).set_axis(X.index)
        result[self.columns] = city.fillna(country).fillna(self.global_)
        return result


def make_pipeline(estimator: Any, use_engineered=True) -> Pipeline:
    return Pipeline([("location", CityLocation()), ("currency", CountryCostNormalizer()), ("feature_engineering", RestaurantFeatureEngineer() if use_engineered else "passthrough"), ("preprocessor", build_preprocessor(use_engineered)), ("model", estimator)])


def calculate_country_weights(X: pd.DataFrame) -> np.ndarray:
    """Moderated inverse-frequency weights from the supplied training rows."""
    countries = X["Country Code"]
    if countries.empty or countries.isna().any():
        raise ValueError("Country weighting requires nonempty, nonmissing country codes.")
    counts = countries.value_counts()
    weights = countries.map(1.0 / np.sqrt(counts)).to_numpy(dtype=float, copy=True)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.2, 5.0)
    return weights / weights.mean()


def country_balanced_mae(X, y_true, y_pred):
    """Mean of country-specific MAEs for represented countries."""
    errors = pd.DataFrame({
        "Country Code": X["Country Code"].to_numpy(),
        "Absolute Error": np.abs(np.asarray(y_true) - np.asarray(y_pred)),
    })
    return float(errors.groupby("Country Code")["Absolute Error"].mean().mean())


def clip_ratings(predictions):
    """Apply the same 0–5 rating bounds used by the application."""
    return np.clip(np.asarray(predictions, dtype=float), 0.0, 5.0)


def clipped_mae(estimator, X, y):
    return -mean_absolute_error(y, clip_ratings(estimator.predict(X)))


def clipped_rmse(estimator, X, y):
    return -float(np.sqrt(mean_squared_error(y, clip_ratings(estimator.predict(X)))))


def clipped_r2(estimator, X, y):
    return r2_score(y, clip_ratings(estimator.predict(X)))


def split_partitions(X, y):
    X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train, X_cal, y_train, y_cal = train_test_split(X_pool, y_pool, test_size=0.25, random_state=RANDOM_STATE)
    return X_train, X_cal, X_test, y_train, y_cal, y_test


def calibration_residuals(actual, predictions):
    actual, predictions = np.asarray(actual, dtype=float), np.asarray(predictions, dtype=float)
    if actual.ndim != 1 or actual.shape != predictions.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(predictions).all() or np.any((actual < 0) | (actual > 5)):
        raise ValueError("Invalid calibration ratings or predictions")
    return np.abs(actual - clip_ratings(predictions))


def conformal_quantile(residuals, coverage):
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or not r.size or not np.isfinite(r).all() or np.any((r < 0) | (r > 5)):
        raise ValueError("Invalid calibration residuals")
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be between zero and one")
    k = int(np.ceil((len(r) + 1) * coverage))

    return float(np.partition(r, k - 1)[k - 1]) if k <= len(r) else 5.0


def prediction_interval(predictions, residuals, coverage):
    pred = np.asarray(predictions, dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    pred = clip_ratings(pred)
    q = conformal_quantile(residuals, coverage)
    return np.maximum(0, pred - q), np.minimum(5, pred + q)


def interval_metrics(actual, lower, upper):
    actual, lower, upper = map(lambda x: np.asarray(x, dtype=float), (actual, lower, upper))
    if actual.ndim != 1 or not actual.size or actual.shape != lower.shape or actual.shape != upper.shape or not all(np.isfinite(x).all() for x in (actual, lower, upper)) or np.any(lower > upper):
        raise ValueError("Invalid interval evaluation arrays")
    return {"Empirical coverage": float(np.mean((actual >= lower) & (actual <= upper))), "Mean interval width": float(np.mean(upper - lower))}


def compare_country_weighting(processed_df):
    """Compare weighting strategies on training CV only; leave production unchanged."""
    X, y = get_features_target(processed_df)
    X_train, _, _, y_train, _, _ = split_partitions(X, y)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for name, estimator in get_candidate_estimators().items():
        for weighted in (False, True):
            fold_mae, fold_balanced_mae = [], []
            for train_idx, val_idx in cv.split(X_train):
                X_fit, y_fit = X_train.iloc[train_idx], y_train.iloc[train_idx]
                X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
                pipeline = make_pipeline(clone(estimator))
                fit_params = {}
                if weighted:
                    fit_params["model__sample_weight"] = calculate_country_weights(X_fit)
                pipeline.fit(X_fit, y_fit, **fit_params)
                predictions = clip_ratings(pipeline.predict(X_val))
                fold_mae.append(mean_absolute_error(y_val, predictions))
                fold_balanced_mae.append(country_balanced_mae(X_val, y_val, predictions))
            results.append({
                "Model": name,
                "Country Weighting": weighted,
                "CV MAE": np.mean(fold_mae),
                "Country Balanced MAE": np.mean(fold_balanced_mae),
            })
    return pd.DataFrame(results).sort_values("Country Balanced MAE").reset_index(drop=True)


def compare_feature_engineering(processed_df):
    """Paired training-only CV; holdout is not used for feature comparison."""
    X, y = get_features_target(processed_df)
    X, _, _, y, _, _ = split_partitions(X, y)
    splits = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X))
    rows = []
    for name, estimator in get_candidate_estimators().items():
        for enhanced in (False, True):
            metrics = []
            for fit, val in splits:
                pipeline = make_pipeline(clone(estimator), use_engineered=enhanced)
                pipeline.fit(X.iloc[fit], y.iloc[fit])
                pred = clip_ratings(pipeline.predict(X.iloc[val]))
                actual = y.iloc[val]
                metrics.append([mean_absolute_error(actual, pred), np.sqrt(mean_squared_error(actual, pred)), r2_score(actual, pred), country_balanced_mae(X.iloc[val], actual, pred)])
            rows.append(dict(zip(["Model", "Engineered", "CV MAE", "CV RMSE", "CV R2", "Country Balanced MAE"], [name, enhanced, *np.mean(metrics, axis=0)])))
    return pd.DataFrame(rows)


def evaluate_and_fit(processed_df: pd.DataFrame) -> dict[str, Any]:
    """Shared protocol: 60/20/20 split; 5-fold CV on train only; independent calibration.

    The best model is selected solely by mean CV MAE. Test metrics are reported
    for all candidates but do not participate in model selection.
    """
    X, y = get_features_target(processed_df)
    X_train, X_cal, X_test, y_train, y_cal, y_test = split_partitions(X, y)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"mae": clipped_mae, "rmse": clipped_rmse, "r2": clipped_r2}
    cv_rows, test_rows = [], []
    errors = {}
    fitted_models, residuals = {}, {}
    coverage_rows, country_rows = [], []
    estimators = get_candidate_estimators()

    for name, estimator in estimators.items():
        pipeline = make_pipeline(estimator)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring,
                                n_jobs=1, return_train_score=False, error_score="raise")
        maes, rmses, r2s = -scores["test_mae"], -scores["test_rmse"], scores["test_r2"]
        cv_rows.append({"Model": name, "MAE mean": maes.mean(), "MAE std": maes.std(ddof=1),
                        "RMSE mean": rmses.mean(), "RMSE std": rmses.std(ddof=1),
                        "R2 mean": r2s.mean(), "R2 std": r2s.std(ddof=1)})
        holdout_model = make_pipeline(clone(estimator)).fit(X_train, y_train)
        fitted_models[name] = holdout_model
        residuals[name] = calibration_residuals(y_cal, holdout_model.predict(X_cal))
        pred = clip_ratings(holdout_model.predict(X_test))
        for level in COVERAGE_LEVELS:
            lo, hi = prediction_interval(pred, residuals[name], level)
            coverage_rows.append({"Model": name, "Target coverage": level, "Calibration rows": len(X_cal), "Test rows": len(X_test), **interval_metrics(y_test, lo, hi)})
            for country in X_test["Country Code"].unique():
                mask = X_test["Country Code"].to_numpy() == country
                if mask.any():
                    country_rows.append({"Model": name, "Target coverage": level, "Country Code": country, "Test rows": int(mask.sum()), **interval_metrics(y_test.to_numpy()[mask], lo[mask], hi[mask])})
        errors[name] = (y_test - pred).abs()
        test_rows.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                          "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                          "R2": r2_score(y_test, pred)})

    cv_df = pd.DataFrame(cv_rows).sort_values("MAE mean").reset_index(drop=True)
    test_df = pd.DataFrame(test_rows).sort_values("MAE").reset_index(drop=True)
    best_name = str(cv_df.iloc[0]["Model"])
    diagnostics = pd.DataFrame({"Country Code": X_test["Country Code"],
                                "Vote range": pd.cut(X_test["Votes"], [-1, 10, 100, 1000, np.inf],
                                                     labels=["0-10", "11-100", "101-1000", "1001+"]),
                                "Error": errors[best_name],
                                "Baseline error": (y_test - y_train.median()).abs()})
    summaries = {column: diagnostics.groupby(column, observed=True).agg(
        Restaurants=("Error", "size"), MAE=("Error", "mean"),
        Baseline_MAE=("Baseline error", "mean")) for column in ["Country Code", "Vote range"]}
    return {
        "artifact_version": ARTIFACT_VERSION,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_splits": N_SPLITS,
        "feature_cols": FEATURE_COLS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cuisine_features": CUISINE_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "rating_bounds": (0.0, 5.0),
        "models": fitted_models,
        "cv_results": cv_df,
        "test_results": test_df,
        "best_model_name": best_name,
        "holdout_groups": summaries,
        "baseline_mae": float(diagnostics["Baseline error"].mean()),
        "training_rows": len(X_train),
        "calibration_rows": len(X_cal), "test_rows": len(X_test),
        "calibration_residuals": residuals,
        "coverage_results": pd.DataFrame(coverage_rows),
        "country_coverage_results": pd.DataFrame(country_rows),
    }


def file_fingerprint(path):
    """Return the SHA-256 digest of a file's contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()



_IMPORTED_SOURCE_HASH = file_fingerprint(__file__)


def get_training_fingerprints(dataset_path):
    source_hash = file_fingerprint(__file__)
    if source_hash != _IMPORTED_SOURCE_HASH:
        raise ValueError("model_utils.py changed since import. Restart the notebook kernel or Streamlit process.")
    return {"dataset_sha256": file_fingerprint(dataset_path),
            "model_utils_sha256": source_hash}


def validate_artifact_freshness(bundle, dataset_path):
    metadata = bundle.get("training_metadata", {})
    if bundle.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("Incompatible artifact version. Retrain using the notebook.")
    for key, value in get_training_fingerprints(dataset_path).items():
        if metadata.get(key) != value:
            raise ValueError(f"Stale model artifact: {key}. Restart the kernel and Run All in restaurant_predict.ipynb.")
    if not metadata.get("trained_at"):
        raise ValueError("Missing training timestamp. Retrain using the notebook.")


def save_model_artifact(bundle: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    return destination


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(Path(path))
    if bundle.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("Model artifact version is incompatible; rerun the notebook training cell.")
    for key in ["models", "best_model_name", "cv_results", "test_results", "holdout_groups", "baseline_mae", "calibration_residuals", "coverage_results", "country_coverage_results", "calibration_rows", "test_rows"]:
        if key not in bundle:
            raise ValueError(f"Model artifact is missing required key: {key}")
    if not isinstance(bundle["models"], dict) or not bundle["models"] or set(bundle["models"]) != set(bundle["calibration_residuals"]):
        raise ValueError("Artifact calibration models do not match fitted models")
    for residual in bundle["calibration_residuals"].values():
        conformal_quantile(residual, 0.90)
        if len(residual) != bundle["calibration_rows"]:
            raise ValueError("Artifact calibration row count mismatch")
    return bundle
