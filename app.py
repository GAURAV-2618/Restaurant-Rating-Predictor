from pathlib import Path
import logging
from datetime import datetime, timezone
import pickle
from logging.handlers import RotatingFileHandler

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from model_utils import (
    CATEGORICAL_FEATURES,
    clip_ratings,
    prediction_interval, COVERAGE_LEVELS,
    CUISINE_FEATURES,
    FEATURE_COLS,
    NUMERIC_FEATURES,
    MODEL_NUMERIC_FEATURES,
    ENGINEERED_FEATURES,
    RestaurantFeatureEngineer,
    REQUIRED_COLUMNS,
    TARGET_COL,
    load_model_artifact,
    file_fingerprint,
    get_training_fingerprints,
    validate_artifact_freshness,
    preprocess_data,
    validate_columns,
)


def prediction_snapshot(average_cost, votes, price_range, country_code, city,
                        selected_cuisines, table_booking, online_delivery, model_name):
    return dict(average_cost=average_cost, votes=votes, price_range=price_range,
                country_code=country_code, city=city, cuisines=tuple(sorted(selected_cuisines)),
                table_booking=table_booking, online_delivery=online_delivery, model_name=model_name)


def initialize_prediction_state(state, artifact_hash):
    result = state.setdefault("prediction_result", None)
    if result is not None and result["artifact_hash"] != artifact_hash:
        state["prediction_result"] = None
        return True
    return False


def save_prediction(state, inputs, artifact_hash, prediction, relative_cost, latitude, longitude, warnings, intervals=None):
    if not np.isfinite(prediction) or not 0 <= prediction <= 5:
        raise ValueError("Invalid saved rating")
    if intervals is not None:
        for lower, upper in intervals.values():
            if not 0 <= lower <= prediction <= upper <= 5:
                raise ValueError("Invalid saved prediction interval")
    state["prediction_result"] = dict(
        inputs=inputs.copy(), artifact_hash=artifact_hash, prediction=float(prediction),
        relative_cost=relative_cost, latitude=latitude, longitude=longitude,
        warnings=list(warnings), intervals=dict(intervals or {}), predicted_at=datetime.now(timezone.utc).isoformat())


def prediction_inputs_changed(result, inputs):
    return result["inputs"] != inputs


def clear_prediction(state):
    state["prediction_result"] = None


st.set_page_config(
    page_title="Restaurant Rating Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Dataset.csv"
ARTIFACT_PATH = BASE_DIR / "model_artifacts" / "restaurant_model.joblib"
LOG_PATH = BASE_DIR / "app.log"
logger = logging.getLogger("restaurant_rating_predictor")
logger.setLevel(logging.INFO)
if not logger.handlers:
    try:
        handler = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False


COUNTRY_NAMES = {
    1: "India", 14: "Australia", 30: "Brazil", 37: "Canada",
    94: "Indonesia", 148: "New Zealand", 162: "Philippines",
    166: "Qatar", 184: "Singapore", 189: "South Africa",
    191: "Sri Lanka", 208: "Turkey", 214: "UAE",
    215: "United Kingdom", 216: "United States",
}


st.markdown(
    """
    <style>
        html, body, [class*="css"] {
            font-size: 18px;
        }
        .main-title {
            font-size: 2.6rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            font-size: 1.2rem;
            color: #888;
            margin-bottom: 1.5rem;
        }
        .prediction-card {
            padding: 1.2rem;
            border-radius: 12px;
            border: 1px solid #ddd;
            background: rgba(128, 128, 128, 0.08);
            text-align: center;
        }
        .prediction-value {
            font-size: 2.5rem;
            font-weight: 700;
        }

        /* Section headers */
        h1 { font-size: 2.4rem !important; }
        h2 { font-size: 1.9rem !important; }
        h3 { font-size: 1.5rem !important; }

        /* Widget labels (City, Country Code, Cuisines, etc.) */
        label, .stMarkdown p, .stCaption, [data-testid="stWidgetLabel"] p {
            font-size: 1.15rem !important;
        }

        /* Text inside dropdowns, inputs, radio buttons */
        .stSelectbox div, .stMultiSelect div, .stNumberInput input,
        .stRadio label, .stTextInput input {
            font-size: 1.1rem !important;
        }

        /* Buttons */
        .stButton button {
            font-size: 1.2rem !important;
            padding: 0.6rem 1rem;
        }

        /* Metrics (Predicted Rating, Model, etc.) */
        [data-testid="stMetricLabel"] {
            font-size: 1.1rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 2.1rem !important;
        }

        /* Static tables (st.table) get larger, more readable cells */
        table {
            font-size: 1.1rem !important;
        }
        table th, table td {
            padding: 0.6rem 0.9rem !important;
        }

        /* Info / success / warning / error banners */
        .stAlert p {
            font-size: 1.1rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_data(dataset_hash, source_hash):
    data = pd.read_csv(DATA_PATH)
    validate_columns(data, REQUIRED_COLUMNS)
    return data, preprocess_data(data)


@st.cache_resource
def load_models(artifact_hash, dataset_hash, source_hash):
    bundle = load_model_artifact(ARTIFACT_PATH)
    validate_artifact_freshness(bundle, DATA_PATH)
    return bundle


@st.cache_data
def get_unique_cuisines(df, country_code=None):
    subset = df if country_code is None else df[df["Country Code"] == country_code]
    exploded = subset["Cuisines"].dropna().str.split(", ").explode().str.strip()
    return sorted(exploded[exploded != ""].unique().tolist())


def validate_prediction_inputs(
    average_cost, votes, price_range, country_code, city,
    selected_cuisines, table_booking, online_delivery, model_name,
    df, models, min_votes,
):
    """Return blocking errors and non-blocking dataset-based warnings."""
    errors, warnings = [], []

    def finite_number(value):
        return (isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                and np.isfinite(value))

    if not finite_number(average_cost) or average_cost <= 0:
        errors.append("Restaurant cost must be a finite positive number.")
    if not finite_number(votes) or votes != int(votes) or votes < min_votes:
        errors.append(f"Votes must be a whole number of at least {min_votes}.")
    if not finite_number(price_range) or price_range not in (1, 2, 3, 4):
        errors.append("Price range must be between 1 and 4.")

    country_data = df.iloc[:0]
    if finite_number(country_code):
        country_data = df.loc[df["Country Code"] == country_code]
    if country_data.empty:
        errors.append("Invalid or unsupported country.")
    elif not isinstance(city, str) or city not in country_data["City"].dropna().values:
        errors.append("Select a valid city for the chosen country.")

    if (not isinstance(selected_cuisines, (list, tuple)) or not selected_cuisines
            or any(not isinstance(c, str) or not c.strip() for c in selected_cuisines)):
        errors.append("Select at least one valid cuisine.")
    else:
        normalized = [c.strip().casefold() for c in selected_cuisines]
        if len(set(normalized)) != len(normalized):
            errors.append("Duplicate cuisines are not allowed.")
        if not country_data.empty and not set(selected_cuisines).issubset(
            get_unique_cuisines(df, country_code)
        ):
            errors.append("One or more selected cuisines are invalid for this country.")

    if not isinstance(table_booking, str) or table_booking not in ("Yes", "No"):
        errors.append("Invalid table booking option.")
    if not isinstance(online_delivery, str) or online_delivery not in ("Yes", "No"):
        errors.append("Invalid online delivery option.")
    if not isinstance(model_name, str) or model_name not in models:
        errors.append("Selected model is unavailable.")

    if not errors:
        costs = pd.to_numeric(country_data["Average Cost for two"], errors="coerce")
        costs = costs[np.isfinite(costs) & (costs > 0)]
        if len(costs) >= 20:
            if average_cost < costs.quantile(0.01):
                warnings.append("Restaurant cost is unusually low for the selected country.")
            elif average_cost > costs.quantile(0.99):
                warnings.append("Restaurant cost is unusually high for the selected country.")
        country_votes = pd.to_numeric(country_data["Votes"], errors="coerce")
        country_votes = country_votes[np.isfinite(country_votes) & (country_votes >= 0)]
        if len(country_votes) >= 20 and votes > country_votes.quantile(0.99):
            warnings.append("Vote count is unusually high for the selected country.")
        counts = country_data["Number of Cuisines"].dropna()
        if not counts.empty and len(selected_cuisines) > counts.max():
            warnings.append("Cuisine count exceeds the observed range for the selected country.")
    return errors, warnings


st.markdown(
    '<div class="main-title">Restaurant Rating Predictor</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    "Predict restaurant ratings with machine learning and explore the data"
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a section",
        [
            "Prediction",
            "Model Comparison",
            "Dataset Overview",
            "Exploratory Analysis",
        ],
    )


try:
    fingerprints = get_training_fingerprints(DATA_PATH)
    raw_df, df = load_data(fingerprints["dataset_sha256"], fingerprints["model_utils_sha256"])
    artifact_hash = file_fingerprint(ARTIFACT_PATH)
    artifact = load_models(artifact_hash, fingerprints["dataset_sha256"], fingerprints["model_utils_sha256"])
    validate_artifact_freshness(artifact, DATA_PATH)
    models = artifact["models"]
    cv_results = artifact["cv_results"]
    test_results = artifact["test_results"]
    best_model_name = artifact["best_model_name"]
    best_model = models[best_model_name]
except FileNotFoundError as exc:
    logger.exception("Required file missing")
    if Path(exc.filename or "").resolve() == DATA_PATH.resolve():
        st.error("Dataset.csv was not found. Place it beside app.py.")
    else:
        st.error("The trained model artifact was not found. Restart the notebook kernel and Run All to regenerate it.")
    st.stop()
except pd.errors.EmptyDataError:
    logger.exception("Empty dataset")
    st.error("Dataset.csv is empty.")
    st.stop()
except (pd.errors.ParserError, UnicodeError):
    logger.exception("Invalid dataset format")
    st.error("Dataset.csv could not be read. Check its format and encoding.")
    st.stop()
except (pickle.UnpicklingError, EOFError):
    logger.exception("Corrupted model artifact")
    st.error("The trained model artifact is corrupted. Retrain using the notebook.")
    st.stop()
except ImportError:
    logger.exception("Model dependency error")
    st.error("A required model dependency is missing or incompatible. Check requirements.txt and your Python environment.")
    st.stop()
except PermissionError:
    logger.exception("File permission error")
    st.error("Unable to access project files. Check file permissions.")
    st.stop()
except ValueError as exc:
    logger.exception("Startup validation failed")
    st.error(str(exc))
    st.stop()
except Exception:
    logger.exception("Unexpected startup error")
    st.error("Unable to initialize the application. Check app.log or the terminal for details.")
    st.stop()


if initialize_prediction_state(st.session_state, artifact_hash):
    st.info("Previous prediction cleared because the trained model changed.")

if page == "Prediction":
    st.header("Predict Restaurant Rating")

    st.info(
        f"Best model by cross-validation (lowest mean MAE): **{best_model_name}**."
    )

    country_options = sorted(
        df["Country Code"].dropna().unique().tolist()
    )
    country_code = st.selectbox(
        "Country Code",
        country_options,
        format_func=lambda c: f"{COUNTRY_NAMES.get(c, 'Unknown')} ({c})",
    )

    country_data = df.loc[df["Country Code"] == country_code]
    valid_costs = country_data["Average Cost for two"]
    valid_costs = valid_costs[np.isfinite(valid_costs) & (valid_costs > 0)]
    default_cost = float(valid_costs.median()) if not valid_costs.empty else 1.0
    if valid_costs.empty:
        st.warning("No valid cost data for this country. Enter the local cost manually.")
    currency_values = country_data["Currency"].dropna().mode()
    currency_name = str(currency_values.iloc[0]) if not currency_values.empty else "Local currency"

    col1, col2 = st.columns(2)

    with col1:
        average_cost = st.number_input(
            f"Average Cost for two ({currency_name})",
            min_value=0.01,
            value=max(0.01, default_cost),
            step=1.0,
            key=f"average_cost_{country_code}",
            help="Default: selected country's median cost. The model normalizes costs using training-country medians.",
        )
        if not valid_costs.empty:
            st.caption(f"Country median cost: {default_cost:,.2f} {currency_name}")

        price_range = st.selectbox(
            "Price range",
            sorted(df["Price range"].dropna().unique().tolist()),
            index=1 if df["Price range"].nunique() > 1 else 0,
        )

        valid_votes = df["Votes"].dropna()
        min_votes = max(1, int(np.ceil(valid_votes.min()))) if not valid_votes.empty else 1
        votes = st.number_input(
            "Votes", min_value=min_votes,
            value=max(min_votes, int(valid_votes.median())) if not valid_votes.empty else min_votes,
            step=1, help=f"Minimum {min_votes} votes required.",
        )
        if votes < 10:
            st.warning("Very few votes. The predicted rating may be less reliable.")
        elif votes < 50:
            st.info("This restaurant has a limited number of votes.")

        table_booking = st.selectbox(
            "Has Table booking",
            ["Yes", "No"],
        )

    with col2:
        online_delivery = st.selectbox(
            "Has Online delivery",
            ["Yes", "No"],
        )

        country_count = int(df["Country Code"].eq(country_code).sum())
        country_percentage = 100 * country_count / len(df)
        st.caption(
            f"Rated restaurants available: {country_count:,} "
            f"({country_percentage:.2f}% of rated data)."
        )
        if country_count < 10:
            st.warning("Very limited country data. Interpret predictions with extreme caution.")
        elif country_count < 50:
            st.warning("Limited country data. Prediction reliability may be reduced.")
        elif country_count < 100:
            st.info("Moderate country data availability.")
        else:
            st.caption("Relatively high country data availability.")
        st.caption("Data availability is not a prediction confidence estimate.")

        cuisine_options = get_unique_cuisines(df, country_code=country_code)
        default_cuisine = (
            ["North Indian"]
            if "North Indian" in cuisine_options
            else cuisine_options[:1]
        )
        selected_cuisines = st.multiselect(
            "Cuisines",
            cuisine_options,
            default=default_cuisine,
            help="The model uses individual cuisine types and the total number of selected cuisines.",
        )

        city_options = sorted(
            df.loc[df["Country Code"] == country_code, "City"].dropna().unique().tolist()
        )
        city = st.selectbox(
            "City",
            city_options,
            help="The model also uses the location, taken as the median coordinates of this city.",
        )

    model_name = st.selectbox(
        "Prediction model",
        list(models.keys()),
        index=list(models.keys()).index(best_model_name),
    )

    current_inputs = prediction_snapshot(average_cost, votes, price_range, country_code, city,
                                         selected_cuisines, table_booking, online_delivery, model_name)
    if st.button("Predict Rating", type="primary", width="stretch"):
        try:
            errors, warnings = validate_prediction_inputs(
                average_cost, votes, price_range, country_code, city,
                selected_cuisines, table_booking, online_delivery, model_name,
                df, models, min_votes,
            )
        except Exception:
            logger.exception("Input validation failed unexpectedly")
            st.error("Unable to validate inputs. See app.log for details.")
            errors, warnings = ["Input validation could not complete."], []
        if errors:
            for error in errors:
                st.error(error)
            logger.warning("Input validation failed: %s", "; ".join(errors))
        else:
            try:
                number_of_cuisines = len(selected_cuisines)

                input_data = pd.DataFrame(
                    [
                        {
                            "Average Cost for two": average_cost,
                            "Price range": price_range,
                            "Votes": votes,
                            "Latitude": np.nan,
                            "Longitude": np.nan,
                            "Cuisines": ", ".join(selected_cuisines),
                            "Number of Cuisines": number_of_cuisines,
                            "City": city,
                            "Country Code": country_code,
                            "Has Table booking": table_booking,
                            "Has Online delivery": online_delivery,
                        }
                    ]
                )[FEATURE_COLS]
                selected_model = models[model_name]
                location = selected_model.named_steps["location"].transform(input_data).iloc[0]
                latitude, longitude = location["Latitude"], location["Longitude"]
                normalized_data = selected_model.named_steps["currency"].transform(input_data)
                relative_cost = float(normalized_data["Relative Cost"].iloc[0])
                raw_prediction = selected_model.predict(input_data)
                if not np.all(np.isfinite(raw_prediction)):
                    raise ValueError("Non-finite raw model prediction")
                prediction = float(clip_ratings(raw_prediction)[0])
                if not np.isfinite(prediction):
                    raise ValueError("Non-finite model prediction")
                intervals = {}
                for level in COVERAGE_LEVELS:
                    lower, upper = prediction_interval(prediction, artifact["calibration_residuals"][model_name], level)
                    intervals[level] = (float(lower), float(upper))
                save_prediction(st.session_state, current_inputs, artifact_hash, prediction, relative_cost, latitude, longitude, warnings, intervals)
                logger.info("Rating prediction completed successfully")
            except Exception:
                logger.exception("Restaurant rating prediction failed")
                st.error("Unable to predict the restaurant rating. Check your inputs and try again. See app.log or the terminal for details.")
                st.info("Any previous successful prediction is retained.")

    result = st.session_state["prediction_result"]
    if result is not None:
        if prediction_inputs_changed(result, current_inputs):
            st.warning("Inputs have changed. Generate a new prediction to update the saved rating.")
        st.caption(f"Prediction generated at (UTC): {result['predicted_at']}")
        for warning in result["warnings"]:
            st.warning(warning)
        saved = result["inputs"]
        prediction = result["prediction"]
        relative_cost, latitude, longitude = (result[k] for k in ("relative_cost", "latitude", "longitude"))
        average_cost, votes, price_range, country_code, city, table_booking, online_delivery, model_name = (
            saved[k] for k in ("average_cost", "votes", "price_range", "country_code", "city", "table_booking", "online_delivery", "model_name"))
        selected_cuisines = saved["cuisines"]
        number_of_cuisines = len(selected_cuisines)
        st.markdown("---")
        st.subheader("Last Prediction Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric("Predicted Rating", f"{prediction:.2f} / 5.00")

        with result_col2:
            st.metric("Model", model_name)

        with result_col3:
            st.metric("Number of Cuisines", number_of_cuisines)

        st.progress(prediction / 5)
        if result.get("intervals"):
            level = st.selectbox("Target prediction coverage", COVERAGE_LEVELS, index=1, format_func=lambda x: f"{x:.0%}")
            lower, upper = result["intervals"][level]
            st.metric("Prediction interval", f"{lower:.2f} – {upper:.2f} / 5")
            fig, ax = plt.subplots(figsize=(8, 1.5))
            ax.hlines(0, lower, upper, linewidth=10, color="steelblue", alpha=0.5)
            ax.plot(prediction, 0, "o", color="black", label="Predicted rating")
            ax.set(xlim=(0, 5), yticks=[], xlabel="Rating")
            ax.legend(loc="upper right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Marginal target coverage under exchangeability, not a probability that this individual rating is correct. Country-specific coverage is not guaranteed.")


        if prediction >= 4.5:
            st.success("Excellent predicted rating")
        elif prediction >= 4.0:
            st.success("Very good predicted rating")
        elif prediction >= 3.5:
            st.info("Good predicted rating")
        elif prediction >= 2.5:
            st.warning("Average predicted rating")
        else:
            st.error("Poor predicted rating")

        st.subheader("Input features used by the model")

        full_row = pd.DataFrame(
            [
                {
                    "Country": f"{COUNTRY_NAMES.get(country_code, 'Unknown')} ({country_code})",
                    "City": city,
                    "Cuisines": ", ".join(selected_cuisines),
                    "Average Cost for two": average_cost,
                    "Relative Cost": (
                        f"{relative_cost:.2f}x"
                        if np.isfinite(relative_cost)
                        else "Unavailable (imputed by model)"
                    ),
                    "Price range": price_range,
                    "Votes": votes,
                    "Has Table booking": table_booking,
                    "Has Online delivery": online_delivery,
                    "Number of Cuisines": number_of_cuisines,
                    "Latitude (city median)": round(latitude, 4),
                    "Longitude (city median)": round(longitude, 4),
                    "Model Used": model_name,
                    "Predicted Rating": round(prediction, 2),
                }
            ]
        )

        summary_table = full_row.astype(str).T.rename(columns={0: "Value"})
        st.table(summary_table)
        if st.button("Clear Prediction", width="stretch"):
            clear_prediction(st.session_state)
            st.rerun()

elif page == "Model Comparison":
    st.header("Model Comparison")
    st.caption(f"Model trained at (UTC): {artifact['training_metadata']['trained_at']}")
    st.success("Model artifact is up to date.")

    st.caption(
        "The shared training utility uses a 60/20/20 training/calibration/test split and "
        "5-fold cross-validation on the training 60%. The model is selected by "
        "lowest mean CV MAE; the held-out test set is used for final reporting. "
        "Deployed pipelines are fitted only on the training partition."
    )

    best_test = test_results[test_results["Model"] == best_model_name].iloc[0]

    metric_cols = st.columns(3)
    metric_cols[0].metric("Best Model (CV)", best_model_name)
    metric_cols[1].metric("Test MAE", f"{best_test['MAE']:.3f}")
    metric_cols[2].metric("Test R²", f"{best_test['R2']:.3f}")

    st.subheader("Cross-validation results (training set)")
    cv_display = cv_results.copy()
    for col in cv_display.columns[1:]:
        cv_display[col] = cv_display[col].round(4)
    st.dataframe(
        cv_display.rename(columns={"R2 mean": "R² mean", "R2 std": "R² std"}),
        width="stretch",
    )

    st.subheader("Hold-out test results")
    test_display = test_results.copy()
    for col in ["MAE", "RMSE", "R2"]:
        test_display[col] = test_display[col].round(4)
    st.dataframe(
        test_display.rename(columns={"R2": "R²"}),
        width="stretch",
    )

    st.subheader("Prediction interval evaluation (independent test set)")
    st.caption(f"Training: {artifact['training_rows']} | Calibration: {artifact['calibration_rows']} | Test: {artifact['test_rows']}")
    coverage = artifact["coverage_results"].copy()
    for column in ["Target coverage", "Empirical coverage"]:
        coverage[column] = coverage[column].map(lambda x: f"{x:.1%}")
    st.dataframe(coverage.round(3), hide_index=True, width="stretch")
    coverage_model = st.selectbox("Interval evaluation model", list(models), index=list(models).index(best_model_name))
    coverage_level = st.selectbox("Country coverage target", COVERAGE_LEVELS, index=1, format_func=lambda x: f"{x:.0%}")
    groups = artifact["country_coverage_results"]
    groups = groups[(groups["Model"] == coverage_model) & (groups["Target coverage"] == coverage_level)].copy()
    groups["Country"] = groups["Country Code"].map(COUNTRY_NAMES).fillna("Unknown")
    groups["Empirical coverage"] = groups["Empirical coverage"].map(lambda x: f"{x:.1%}")
    groups["Evaluation Status"] = np.where(groups["Test rows"] < 10, "Small sample", "Available")
    st.dataframe(groups.round(3), hide_index=True, width="stretch")
    st.caption("Small country groups have unstable coverage estimates; global calibration does not guarantee country-level coverage.")
    st.caption(f"Training-median baseline holdout MAE: {artifact['baseline_mae']:.3f}")
    st.subheader("Selected model performance by group")
    group = st.selectbox("Group holdout results by", list(artifact["holdout_groups"]))
    st.dataframe(artifact["holdout_groups"][group].round(3), width="stretch")

    st.subheader("Country-wise Model Performance")
    country_results = artifact["holdout_groups"]["Country Code"].reset_index()
    country_results["Country"] = country_results["Country Code"].map(COUNTRY_NAMES).fillna("Unknown")
    country_results["Evaluation Status"] = np.where(
        country_results["Restaurants"] < 10,
        "Insufficient test samples", "Available"
    )
    st.metric("Country-balanced holdout MAE", f"{country_results['MAE'].mean():.3f}")
    st.dataframe(
        country_results[["Country", "Restaurants", "MAE", "Baseline_MAE", "Evaluation Status"]].round(3),
        width="stretch", hide_index=True,
    )
    missing_countries = set(df["Country Code"].dropna()) - set(country_results["Country Code"])
    if missing_countries:
        st.warning("No holdout samples for: " + ", ".join(
            COUNTRY_NAMES.get(c, str(c)) for c in sorted(missing_countries)
        ))
    st.caption(
        "Country-balanced MAE gives equal weight to each country represented in the holdout. "
        "Small test groups have unstable error estimates. These results describe the selected "
        "best model, not every selectable prediction model."
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric in zip(axes, ["MAE mean", "RMSE mean", "R2 mean"]):
        ordered = cv_results.sort_values(metric, ascending=(metric != "R2 mean"))
        ax.bar(ordered["Model"], ordered[metric])
        ax.set_title(metric.replace("R2", "R²") + " (cross-validation)")
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle(
        "Model Comparison: lower MAE/RMSE and higher R² are better"
    )
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    final_estimator = best_model.named_steps["model"]
    encoded_names = best_model.named_steps["preprocessor"].get_feature_names_out()

    encoded_names = [name.split("__", 1)[-1] for name in encoded_names]

    if hasattr(final_estimator, "feature_importances_"):
        values = final_estimator.feature_importances_
        title = f"{best_model_name} Feature Importance (top 15)"
        xlabel = "Importance"
    elif hasattr(final_estimator, "coef_"):
        values = np.ravel(final_estimator.coef_)
        title = f"{best_model_name} Coefficients (top 15)"
        xlabel = "Coefficient Value"
        st.caption(
            "Coefficients are not scaled, so their sizes cannot be compared across features."
        )
    else:
        values = None

    if values is not None:
        feature_data = pd.DataFrame(
            {
                "Feature": encoded_names,
                "Value": values,
            }
        )

        feature_data = (
            feature_data.sort_values("Value", key=abs, ascending=False)
            .head(15)
            .iloc[::-1]
        )

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(feature_data["Feature"], feature_data["Value"])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Features (categories are one-hot encoded)")
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

elif page == "Dataset Overview":
    st.header("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Rows", f"{len(raw_df):,}")
    c2.metric("Processed Rows", f"{len(df):,}")
    c3.metric("Columns", f"{len(raw_df.columns):,}")
    c4.metric(
        "Unrated Removed",
        f"{(raw_df[TARGET_COL] == 0).sum():,}",
    )

    rated_raw = raw_df[raw_df[TARGET_COL] > 0]
    placeholder_coord_count = int(
        ((rated_raw["Latitude"] == 0) | (rated_raw["Longitude"] == 0)).sum()
    )
    zero_cost_count = int((rated_raw["Average Cost for two"] == 0).sum())
    st.caption(
        f"Among the rated restaurants, {placeholder_coord_count} have placeholder "
        f"coordinates (0) and {zero_cost_count} have an average cost of 0. These "
        "are marked missing. Maps omit missing locations. Models learn city locations and cost imputation from training rows."
    )

    st.subheader("Country-wise Dataset Distribution")
    country_distribution = (
        df["Country Code"].value_counts().rename_axis("Country Code")
        .reset_index(name="Restaurants")
    )
    country_distribution["Country"] = country_distribution["Country Code"].map(COUNTRY_NAMES).fillna("Unknown")
    country_distribution["Percentage"] = 100 * country_distribution["Restaurants"] / len(df)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=country_distribution, x="Restaurants", y="Country", color="steelblue", ax=ax)
    ax.set_title("Rated Restaurants by Country")
    ax.set_xlabel("Number of Restaurants (log scale)")
    ax.set_ylabel("Country")
    ax.set_xscale("log")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(country_distribution[["Country", "Restaurants", "Percentage"]].round(2),
                 width="stretch", hide_index=True)
    if not country_distribution.empty:
        largest = country_distribution.iloc[0]
        st.warning(
            f"{largest['Country']} accounts for {largest['Percentage']:.2f}% of rated records. "
            "Predictions for underrepresented countries should be interpreted carefully."
        )

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(10), width="stretch")

    st.subheader("Column Information")

    dtype_summary = pd.DataFrame(
        {
            "Column": raw_df.columns,
            "Data Type": raw_df.dtypes.astype(str).values,
            "Non-Null Count": raw_df.notna().sum().values,
            "Missing Count": raw_df.isna().sum().values,
            "Unique Values": raw_df.nunique().values,
        }
    )

    st.dataframe(dtype_summary, width="stretch")

    st.subheader("Numerical Statistics (rated restaurants, after cleaning)")
    st.caption("Raw cost statistics combine different local currencies and are not directly comparable.")

    numerical_cols = [
        "Average Cost for two",
        TARGET_COL,
        "Votes",
        "Price range",
    ]

    st.dataframe(
        df[numerical_cols].describe().round(2),
        width="stretch",
    )

    st.subheader("Feature Columns Used for Prediction")
    st.write("Raw numeric inputs:", NUMERIC_FEATURES)
    st.write("Numeric features used by the model:", MODEL_NUMERIC_FEATURES)
    st.write("Automatically engineered features:", ENGINEERED_FEATURES)
    st.info("Restaurant costs are normalized relative to the median restaurant cost in each country.")
    st.write("Categorical (one-hot encoded):", CATEGORICAL_FEATURES)
    st.write("Multi-label features:", CUISINE_FEATURES)
    st.info("The model uses individual cuisine types along with the number of cuisines.")

else:
    st.header("Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Ratings",
            "Price & Delivery",
            "Cuisines",
            "Location & Correlation",
        ]
    )

    with tab1:
        st.subheader("Aggregate Rating Distribution")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(
            df["Aggregate rating"],
            bins=20,
            kde=True,
            ax=ax,
        )
        ax.set_title("Distribution of Aggregate Rating")
        st.pyplot(fig)
        plt.close(fig)

        rating_counts = df["Rating text"].value_counts()

        fig, ax = plt.subplots(figsize=(8, 5))
        rating_counts.plot(kind="bar", ax=ax)
        ax.set_title("Rating Text Distribution")
        ax.set_xlabel("Rating Text")
        ax.set_ylabel("Number of Restaurants")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        st.subheader("Table Booking and Online Delivery")

        table_booking_dist = (
            df["Has Table booking"].value_counts(normalize=True) * 100
        )
        online_delivery_dist = (
            df["Has Online delivery"].value_counts(normalize=True) * 100
        )

        c1, c2 = st.columns(2)
        c1.metric(
            "Table Booking Available",
            f"{table_booking_dist.get('Yes', 0):.2f}%",
        )
        c2.metric(
            "Online Delivery Available",
            f"{online_delivery_dist.get('Yes', 0):.2f}%",
        )

        avg_rating_by_booking = df.groupby(
            "Has Table booking"
        )["Aggregate rating"].mean()

        fig, ax = plt.subplots(figsize=(7, 5))
        avg_rating_by_booking.plot(kind="bar", ax=ax)
        ax.set_title("Average Rating: Table Booking vs No Table Booking")
        ax.set_xlabel("Has Table Booking")
        ax.set_ylabel("Average Rating")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        delivery_by_price_range = df.groupby(
            "Price range"
        )["Has Online delivery"].apply(
            lambda x: (x == "Yes").mean() * 100
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        delivery_by_price_range.plot(kind="bar", ax=ax)
        ax.set_title(
            "Percentage of Restaurants with Online Delivery by Price Range"
        )
        ax.set_xlabel("Price Range")
        ax.set_ylabel("Percentage Offering Online Delivery (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        avg_rating_by_price_range = df.groupby(
            "Price range"
        )["Aggregate rating"].mean()

        fig, ax = plt.subplots(figsize=(7, 5))
        avg_rating_by_price_range.plot(kind="bar", ax=ax)
        ax.set_title("Average Rating by Price Range")
        ax.set_xlabel("Price Range")
        ax.set_ylabel("Average Rating")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        st.subheader("Cuisine Analysis")

        cuisine_df = df[
            ["Cuisines", "Aggregate rating", "Votes"]
        ].copy()

        cuisine_df["Cuisines"] = cuisine_df["Cuisines"].str.split(", ")
        cuisine_exploded = cuisine_df.explode("Cuisines")

        cuisine_votes = (
            cuisine_exploded.groupby("Cuisines")["Votes"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        cuisine_votes.plot(kind="bar", ax=ax)
        ax.set_title(
            "Top 10 Cuisines by Total Votes "
            "(Most Popular with Customers)"
        )
        ax.set_xlabel("Cuisine")
        ax.set_ylabel("Total Votes")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        cuisine_counts = cuisine_exploded["Cuisines"].value_counts()
        eligible_cuisines = cuisine_counts[cuisine_counts >= 20].index

        cuisine_avg_rating = (
            cuisine_exploded[
                cuisine_exploded["Cuisines"].isin(eligible_cuisines)
            ]
            .groupby("Cuisines")["Aggregate rating"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        cuisine_avg_rating.plot(kind="bar", ax=ax)
        ax.set_title(
            "Top 10 Highest-Rated Cuisines (min. 20 restaurants)"
        )
        ax.set_xlabel("Cuisine")
        ax.set_ylabel("Average Rating")
        ax.set_ylim(0, 5)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            cuisine_avg_rating.round(2).rename("Average Rating"),
            width="stretch",
        )

    with tab4:
        st.subheader("Restaurant Locations")

        fig, ax = plt.subplots(figsize=(9, 6))
        scatter = ax.scatter(
            df["Longitude"],
            df["Latitude"],
            c=df["Aggregate rating"],
            s=10,
            alpha=0.5,
        )
        ax.set_title("Restaurant Locations by Aggregate Rating")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        fig.colorbar(scatter, ax=ax, label="Aggregate Rating")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        analysis_df = df.copy()
        valid_cost = analysis_df["Average Cost for two"].where(
            np.isfinite(analysis_df["Average Cost for two"])
            & (analysis_df["Average Cost for two"] > 0)
        )
        country_medians = valid_cost.groupby(analysis_df["Country Code"]).transform("median")
        analysis_df["Relative Cost"] = valid_cost / country_medians.where(country_medians > 0)
        analysis_df = RestaurantFeatureEngineer().fit_transform(analysis_df)
        corr_features = MODEL_NUMERIC_FEATURES + [TARGET_COL]
        corr_matrix = analysis_df[corr_features].corr()

        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax,
        )
        ax.set_title(
            "Correlation Between Numeric Features and Aggregate Rating"
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        location_corr = df[
            ["Longitude", "Latitude", "Aggregate rating"]
        ].corr()

        st.subheader("Location Correlation")
        st.dataframe(location_corr.round(3), width="stretch")

st.sidebar.divider()
st.sidebar.caption(
    "Restaurant Rating Predictor"
)