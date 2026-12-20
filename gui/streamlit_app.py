"""Interactive interface for the integrated Team 61 inference backend."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.unified_predictor import UnifiedPredictor  # noqa: E402


TASKS = {
    "ADR estimate": "regression",
    "Cancellation risk": "classification",
    "Guest segment": "clustering",
}
MODEL_LABELS = {
    "linear_regression": "Linear regression",
    "random_forest": "Random forest (ADR 5400 excluded)",
    "xgboost": "XGBoost",
    "selected_rf": "Selected random forest",
    "tuned_lr": "Tuned logistic regression",
    "tuned_dt": "Tuned decision tree",
    "baseline_lr": "Baseline logistic regression",
    "baseline_dt": "Baseline decision tree",
    "baseline_rf": "Baseline random forest",
    "lr_pca": "Logistic regression with PCA",
    "dt_pca": "Decision tree with PCA",
    "lr_lda": "Logistic regression with LDA",
    "kmeans": "MiniBatch K-Means (7 clusters)",
    "gmm": "Gaussian mixture (4 clusters)",
}
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
CLUSTER_NAMES = {
    "kmeans": {
        0: "Short-stay couple", 1: "Longer-stay couple",
        2: "Single guest, short lead", 3: "Booking with a baby",
        4: "Family with a child", 5: "Weekend couple",
        6: "Early-booked couple",
    },
    "gmm": {
        0: "Couple booking", 1: "Family stay",
        2: "Very early booking", 3: "Single guest, short stay",
    },
}

st.set_page_config(page_title="Sasha Grand | Booking Intelligence", page_icon="🏨", layout="wide")


@st.cache_data(show_spinner=False)
def load_metadata():
    shared = PROJECT_ROOT / "gui" / "shared"
    schema = json.loads((shared / "input_schema.json").read_text(encoding="utf-8-sig"))
    example = json.loads((shared / "example_input.json").read_text(encoding="utf-8-sig"))
    return schema, example


@st.cache_resource(show_spinner="Preparing model service…")
def load_predictor():
    return UnifiedPredictor(n_jobs=4)


def category(label: str, name: str, values: list[str], default: str):
    options = [str(value).strip() for value in values]
    default = str(default).strip()
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, key=f"input_{name}")


def optional_id(label: str, name: str, default: str, help_text: str):
    value = st.text_input(label, value=default, key=f"input_{name}", help=help_text).strip()
    if value.upper() in {"", "NULL", "NONE", "NAN", "NA", "NOAGENT"}:
        return None
    return value


def booking_form(schema: dict, defaults: dict):
    accepted = schema["accepted_categories"]
    with st.form("booking_form", border=True):
        st.markdown("### Stay and guest details")
        a, b, c = st.columns(3)
        with a:
            lead = st.number_input("Lead time (days)", 0, 1500, int(defaults["LeadTime"]))
            year = st.number_input("Arrival year", 2015, 2017, int(defaults["ArrivalDateYear"]))
            month = category("Arrival month", "month", MONTHS, defaults["ArrivalDateMonth"])
        with b:
            week = st.number_input("Arrival week", 1, 53, max(1, int(defaults["ArrivalDateWeekNumber"])))
            day = st.number_input("Arrival day", 1, 31, max(1, int(defaults["ArrivalDateDayOfMonth"])))
            weekend = st.number_input("Weekend nights", 0, 60, int(defaults["StaysInWeekendNights"]))
        with c:
            weekdays = st.number_input("Week nights", 0, 60, int(defaults["StaysInWeekNights"]))
            adults = st.number_input(
                "Adults", 1, 50, max(1, int(defaults["Adults"])),
                help="At least one adult is required; children-only bookings are not supported.",
            )
            children = st.number_input("Children", 0, 20, int(defaults["Children"]))
            babies = st.number_input("Babies", 0, 10, int(defaults["Babies"]))

        st.markdown("### Booking details")
        d, e, f = st.columns(3)
        with d:
            meal = category("Meal plan", "meal", accepted["Meal"], defaults["Meal"])
            country = category("Guest country", "country", accepted["Country"], defaults["Country"])
        with e:
            market = category("Market segment", "market", accepted["MarketSegment"], defaults["MarketSegment"])
            channel = category("Distribution channel", "channel", accepted["DistributionChannel"], defaults["DistributionChannel"])
        with f:
            room = category("Reserved room type", "room", accepted["ReservedRoomType"], defaults["ReservedRoomType"])
            customer = category("Customer type", "customer", accepted["CustomerType"], defaults["CustomerType"])
            agent = optional_id("Agent ID", "agent", str(defaults.get("Agent", "")).strip(), "Leave blank when there is no agent.")
            company = optional_id("Company ID", "company", str(defaults.get("Company", "")).strip(), "Leave blank when there is no company.")

        submitted = st.form_submit_button("Run selected predictions", type="primary", width="stretch")

    booking = {
        "LeadTime": int(lead), "ArrivalDateYear": int(year),
        "ArrivalDateMonth": month, "ArrivalDateWeekNumber": int(week),
        "ArrivalDateDayOfMonth": int(day), "StaysInWeekendNights": int(weekend),
        "StaysInWeekNights": int(weekdays), "Adults": int(adults),
        "Children": int(children), "Babies": int(babies), "Meal": meal,
        "Country": country, "MarketSegment": market,
        "DistributionChannel": channel, "ReservedRoomType": room,
        "CustomerType": customer, "Agent": agent, "Company": company,
    }
    return booking, submitted


def show_results(results: dict):
    st.subheader("Prediction results")
    columns = st.columns(len(results))
    if "regression" in results:
        result = results["regression"]
        with columns[list(results).index("regression")]:
            st.markdown("#### Estimated daily rate")
            st.metric("Predicted ADR", f"€{result['predicted_adr']:,.2f}")
            st.caption(MODEL_LABELS.get(result["model"], result["model"]))
    if "classification" in results:
        result = results["classification"]
        with columns[list(results).index("classification")]:
            st.markdown("#### Cancellation risk")
            st.metric("Booking outcome", "Likely to cancel" if result["is_canceled"] else "Likely to stay")
            st.metric("Cancellation probability", f"{result['cancellation_probability']:.1%}")
            st.progress(result["cancellation_probability"])
            st.caption(MODEL_LABELS.get(result["model"], result["model"]))
    if "clustering" in results:
        result = results["clustering"]
        with columns[list(results).index("clustering")]:
            st.markdown("#### Booking segment")
            name = CLUSTER_NAMES.get(result["model"], {}).get(result["cluster"], "Booking segment")
            st.caption("Assigned segment")
            st.markdown(f"### {name}")
            st.caption(f"Cluster {result['cluster']}")
            st.caption(f"{MODEL_LABELS.get(result['model'], result['model'])} · {result['number_of_clusters']} clusters")
            for idx, probability in enumerate(result.get("membership_probabilities", [])):
                st.write(f"{CLUSTER_NAMES['gmm'].get(idx, f'Cluster {idx}')}: {probability:.1%}")
        st.info("Cluster names summarize typical validation profiles, not guarantees about individual bookings.")


@st.cache_data(show_spinner=False)
def read_project_csv(relative_path: str) -> pd.DataFrame:
    path = (PROJECT_ROOT / relative_path).resolve()
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        raise FileNotFoundError(relative_path)
    return pd.read_csv(path)


def show_project_table(relative_path: str, title: str, columns: list[str] | None = None, note: str | None = None):
    path = (PROJECT_ROOT / relative_path).resolve()
    st.markdown(f"#### {title}")
    if note:
        st.caption(note)
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        st.info(f"This result file is not present in this project copy: {relative_path}")
        return
    try:
        frame = read_project_csv(relative_path)
    except Exception as exc:
        st.warning(f"Could not load this result table: {exc}")
        return
    if columns:
        frame = frame[[column for column in columns if column in frame.columns]]
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "Download CSV",
        data=path.read_bytes(),
        file_name=path.name,
        mime="text/csv",
        key=f"download_{relative_path.replace('/', '_').replace('\\\\', '_')}",
    )


def show_project_image(relative_path: str, caption: str):
    path = PROJECT_ROOT / relative_path
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


@st.cache_data(show_spinner=False)
def read_project_json(relative_path: str):
    path = (PROJECT_ROOT / relative_path).resolve()
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        raise FileNotFoundError(relative_path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def show_project_json(relative_path: str, title: str):
    path = (PROJECT_ROOT / relative_path).resolve()
    st.markdown(f"#### {title}")
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        st.info(f"This configuration file is not present: {relative_path}")
        return
    try:
        st.json(read_project_json(relative_path), expanded=False)
        st.download_button(
            "Download JSON",
            data=path.read_bytes(),
            file_name=path.name,
            mime="application/json",
            key=f"download_json_{relative_path.replace('/', '_')}",
        )
    except Exception as exc:
        st.warning(f"Could not load this configuration: {exc}")


def classification_comparison_path() -> str | None:
    matches = sorted((PROJECT_ROOT / "outputs/milestone2/classification/comparison").glob("*/all_models_comparison.csv"))
    if not matches:
        return None
    return matches[-1].relative_to(PROJECT_ROOT).as_posix()


def render_project_results():
    st.header("Project analysis and model comparisons")
    st.write("Browse the saved evaluation tables, figures, and data audits. These are loaded from the project outputs; this page does not retrain models.")
    section = st.selectbox(
        "Choose a results section",
        ["Regression", "Classification", "Clustering", "PCA and LDA", "Data and feature audit"],
        key="results_section",
    )

    if section == "Regression":
        st.subheader("Regression: ADR")

        st.info(
            "The live Random Forest excludes the single ADR 5400 "
            "training observation and uses standard mean aggregation. "
            "The current model has validation and cross-validation "
            "results; it has not received a new final test evaluation."
        )

        show_project_table(
            "outputs/milestone2/regression/robustness/"
            "target_treatment/exclude_5400/metrics.csv",
            "Current Random Forest validation metrics"
        )

        st.subheader("Currently deployed regression models — validation")
        current_path = PROJECT_ROOT / "outputs/milestone2/regression/final_comparison/inference_verification_outlier_excluded/validation_metrics.csv"
        if current_path.is_file():
            current = pd.read_csv(current_path)[["Model", "MAE", "RMSE", "R2"]]
            current["Model"] = current["Model"].replace({"linear": "Linear Regression", "random_forest": "Random Forest (ADR 5400 excluded)", "xgboost": "XGBoost"})
            st.dataframe(current, hide_index=True, use_container_width=True)
            st.bar_chart(current.set_index("Model")[["MAE", "RMSE"]], stack=False)
            st.caption("Validation only: XGBoost has the lowest MAE and RMSE and highest R² among these deployed models. Random Forest remains an available option, not the validation winner.")
        else:
            st.warning("Current inference verification metrics are missing. Run the regression inference verification script.")

        st.subheader("Current Random Forest: robustness cross-validation")
        cv_path = PROJECT_ROOT / "outputs/milestone2/regression/robustness/cross_validation/cv_summary.csv"
        if cv_path.is_file():
            cv = pd.read_csv(cv_path)
            cv = cv.loc[cv["ExperimentID"].eq("exclude_5400"), ["Experiment", "MeanMAE", "StdMAE", "MeanRMSE", "MeanR2"]]
            st.dataframe(cv, hide_index=True, use_container_width=True)
            st.caption("Five-fold robustness CV; the outlier is excluded from fold training when present, not from held-out fold evaluation. This is not a fresh independent test.")
        else:
            st.warning("Current Random Forest cross-validation summary is missing.")

        st.subheader("Historical regression comparisons")

        st.caption(
            "The following preserved results and selections describe "
            "the earlier regression experiments, including the "
            "previous median Random Forest."
        )
        show_project_table(
            "outputs/milestone2/regression/final_comparison/baseline_vs_tuned.csv",
            "Baseline, tuned, and final validation comparison",
            ["Algorithm", "Evaluation", "Baseline_MAE", "Tuned_MAE", "Final_MAE", "Baseline_RMSE", "Tuned_RMSE", "Final_RMSE", "Baseline_R2", "Tuned_R2", "Final_R2"],
            "Lower MAE/RMSE and higher R² indicate better fit.",
        )
        show_project_table("outputs/milestone2/regression/final_comparison/cross_validation.csv", "Grouped cross-validation summary")
        show_project_json("outputs/milestone2/regression/final_comparison/model_selection.json", "Historical selected regression model")
        show_project_json("outputs/milestone2/regression/final_comparison/hyperparameters.json", "Historical regression configurations")
        st.warning("The project README identifies revised regression test figures as post-test robustness assessments, not fresh independent test results. The original and revised records are shown separately below.")
        show_project_table("outputs/milestone2/regression/final_comparison/original_test_results.csv", "Original held-out test results")
        show_project_table("outputs/milestone2/regression/final_comparison/revised_test_results.csv", "Post-test robustness assessment")
        show_project_table("outputs/milestone2/regression/final_comparison/final_model_test_summary.csv", "Robustness metrics by final model")
        left, right = st.columns(2)
        with left:
            show_project_image("outputs/milestone2/regression/final_comparison/figures/baseline_vs_final_MAE.png", "Historical validation MAE: baseline vs final")
        with right:
            show_project_image("outputs/milestone2/regression/final_comparison/figures/accuracy_efficiency_tradeoff.png", "Historical regression accuracy and efficiency tradeoff")

    elif section == "Classification":
        st.subheader("Classification: booking cancellation")
        comparison = classification_comparison_path()
        if comparison:
            show_project_table(
                comparison,
                "Baseline and tuned model comparison",
                ["Label", "Stage", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AveragePrecision", "CV_F1_Mean", "TrainingSeconds"],
                "Validation metrics and grouped cross-validation results from the saved model comparison.",
            )
            params_path = str(Path(comparison).with_name("best_parameters.json").as_posix())
            show_project_json(params_path, "Classification tuning configurations")
        else:
            st.info("The classification comparison table is not present in this project copy.")
        show_project_table(
            "outputs/milestone2/classification/final_test/test_metrics.csv",
            "Selected classifier: final test metrics",
            ["Model", "TestRows", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AveragePrecision", "TrueNegatives", "FalsePositives", "FalseNegatives", "TruePositives"],
        )
        show_project_table("outputs/milestone2/classification/final_test/validation_vs_test.csv", "Validation vs test")
        left, right = st.columns(2)
        with left:
            show_project_image("outputs/milestone2/classification/comparison/20261208_203547_871143/baseline_vs_tuned.png", "Classification: baseline vs tuned")
        with right:
            show_project_image("outputs/milestone2/classification/final_test/final_test_plots.png", "Final test evaluation plots")

    elif section == "Clustering":
        st.subheader("Clustering: discovered booking segments")
        st.caption("Silhouette and Davies–Bouldin scores summarize internal cluster separation; Ward hierarchical clustering uses a documented sample.")
        show_project_table("outputs/milestone2/clustering/verified_final/minibatch_kmeans/comparison.csv", "MiniBatch K-Means parameter comparison")
        show_project_table("outputs/milestone2/clustering/verified_final/gmm/comparison.csv", "Gaussian mixture parameter comparison")
        show_project_table("outputs/milestone2/clustering/verified_final/agglomerative/comparison.csv", "Agglomerative clustering comparison")
        show_project_json("outputs/milestone2/clustering/verified_final/minibatch_kmeans/selected_parameters.json", "Selected K-Means settings")
        show_project_json("outputs/milestone2/clustering/verified_final/gmm/selected_parameters.json", "Selected GMM settings")
        left, right = st.columns(2)
        with left:
            show_project_table("outputs/milestone2/clustering/verified_final/minibatch_kmeans/cluster_sizes.csv", "K-Means cluster sizes")
            show_project_table("outputs/milestone2/clustering/verified_final/minibatch_kmeans/numerical_profiles.csv", "K-Means booking profiles")
            show_project_table("outputs/milestone2/clustering/verified_final/minibatch_kmeans/Meal_profiles.csv", "K-Means meal profiles")
            show_project_table("outputs/milestone2/clustering/verified_final/minibatch_kmeans/ReservedRoomType_profiles.csv", "K-Means room profiles")
        with right:
            show_project_table("outputs/milestone2/clustering/verified_final/gmm/cluster_sizes.csv", "GMM cluster sizes")
            show_project_table("outputs/milestone2/clustering/verified_final/gmm/numerical_profiles.csv", "GMM booking profiles")
            show_project_table("outputs/milestone2/clustering/verified_final/gmm/Meal_profiles.csv", "GMM meal profiles")
            show_project_table("outputs/milestone2/clustering/verified_final/gmm/ReservedRoomType_profiles.csv", "GMM room profiles")
        show_project_image("outputs/milestone2/clustering/verified_final/minibatch_kmeans/pca_clusters.png", "K-Means clusters visualized in a PCA projection")
        show_project_image("outputs/milestone2/clustering/verified_final/gmm/pca_clusters.png", "GMM clusters visualized in a PCA projection")
        show_project_image("outputs/milestone2/clustering/verified_final/agglomerative/ward_k3_dendrogram.png", "Ward hierarchical clustering dendrogram")


        st.divider()
        st.subheader("Selected hierarchical clustering: Ward K=4")
        st.caption("Analysis of a 5,000-booking training sample. Agglomerative clustering does not natively predict new bookings.")
        show_project_json("outputs/milestone2/clustering/verified_final/agglomerative/current_selection.json", "Selected Ward settings")
        st.info("Ward K=4 separates early bookings from standard couples. It improves cluster distribution but has lower mean silhouette than K=3. Singleton sensitivity remains.")
        show_project_table("outputs/milestone2/clustering/verified_final/agglomerative/final_candidates/ward_k4/cluster_sizes.csv", "Ward K=4 cluster sizes")
        show_project_table("outputs/milestone2/clustering/verified_final/agglomerative/final_candidates/ward_k4/numerical_profiles.csv", "Ward K=4 booking profiles")
        show_project_table("outputs/milestone2/clustering/verified_final/agglomerative/final_candidates/ward_k4/Meal_profiles.csv", "Ward K=4 meal profiles")
        show_project_table("outputs/milestone2/clustering/verified_final/agglomerative/final_candidates/ward_k4/ReservedRoomType_profiles.csv", "Ward K=4 room profiles")
        show_project_image("outputs/milestone2/clustering/verified_final/agglomerative/final_candidates/ward_k4/pca_clusters.png", "Ward K=4 PCA projection")

    elif section == "PCA and LDA":
        st.subheader("Dimensionality reduction")
        show_project_table(
            "outputs/milestone2/dimensionality_reduction/comparison/pca_lda_comparison.csv",
            "Original features vs PCA and LDA",
            ["Experiment", "Features", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AveragePrecision", "CV_F1_Mean", "CV_F1_Std"],
        )
        show_project_json("outputs/milestone2/dimensionality_reduction/pca/selected_pca.json", "Selected PCA configuration")
        variance_path = "outputs/milestone2/dimensionality_reduction/pca/explained_variance.csv"
        try:
            variance = read_project_csv(variance_path)
            if {"Component", "ExplainedVariance", "CumulativeVariance"}.issubset(variance.columns):
                st.markdown("#### PCA explained variance")
                st.line_chart(variance.set_index("Component")[["CumulativeVariance"]])
                st.dataframe(variance, hide_index=True, width="stretch")
                st.download_button("Download PCA variance CSV", data=(PROJECT_ROOT / variance_path).read_bytes(), file_name="explained_variance.csv", mime="text/csv", key="download_pca_variance")
        except Exception as exc:
            st.info(f"PCA variance results are unavailable: {exc}")
        left, right = st.columns(2)
        with left:
            show_project_image("outputs/milestone2/dimensionality_reduction/figures/performance_comparison.png", "Classifier performance across feature representations")
        with right:
            show_project_image("outputs/milestone2/dimensionality_reduction/figures/pca_selection.png", "PCA component selection")
        show_project_image("outputs/milestone2/dimensionality_reduction/figures/lda_projection.png", "LDA projection")

    else:
        st.subheader("Data understanding and feature audit")
        show_project_table("outputs/milestone1/eda/tables/data_quality_summary.csv", "Dataset quality summary")
        show_project_table("outputs/milestone1/eda/tables/missing_values_verified.csv", "Verified missing-value interpretation")
        show_project_table("outputs/milestone1/eda/tables/numerical_statistics.csv", "Numerical feature summary")
        show_project_table("outputs/milestone1/eda/tables/market_segment_statistics.csv", "Market segment summary")
        show_project_table("outputs/milestone1/eda/tables/deposit_type_statistics.csv", "Deposit type summary")
        show_project_table(
            "outputs/audit/milestone1_feature_leakage_review.csv",
            "Feature roles and leakage review",
            ["Feature", "RegressionRole", "ClassificationRole", "ClusteringRole", "Reason", "FinalReviewStatus", "AuditNote"],
        )
        show_project_table("outputs/splits/figures/split_statistics.csv", "Train, validation, and test split summary")
        eda_figures = {
            "Missing values": "outputs/milestone1/eda/01_data_quality/01_missing_values.png",
            "Verified missing-value patterns": "outputs/milestone1/eda/01_data_quality/01_missing_values_verified.png",
            "ADR distribution": "outputs/milestone1/eda/02_pricing/02_adr_distribution.png",
            "ADR outliers": "outputs/milestone1/eda/02_pricing/03_adr_boxplot.png",
            "Booking lead time": "outputs/milestone1/eda/03_booking_behavior/04_lead_time.png",
            "Length of stay": "outputs/milestone1/eda/03_booking_behavior/05_length_of_stay.png",
            "Cancellation counts": "outputs/milestone1/eda/04_cancellations/06_cancellation_counts.png",
            "Market segment": "outputs/milestone1/eda/04_cancellations/07_market_segment.png",
            "Deposit type": "outputs/milestone1/eda/04_cancellations/08_deposit_type.png",
            "Monthly bookings": "outputs/milestone1/eda/05_seasonality/09_monthly_bookings.png",
            "Monthly ADR": "outputs/milestone1/eda/05_seasonality/10_monthly_adr.png",
            "Feature correlations": "outputs/milestone1/eda/06_relationships/11_correlation_heatmap.png",
        }
        selected_figure = st.selectbox("Explore an EDA figure", list(eda_figures), key="eda_figure")
        show_project_image(eda_figures[selected_figure], selected_figure)


from gui.sasha_grand.welcome import render_welcome

render_welcome()

schema, defaults = load_metadata()
st.markdown(
    """<style>
    .block-container{padding-top:2rem;padding-bottom:3rem;max-width:1380px}
    .hero{padding:1.4rem 1.7rem;border-radius:18px;background:linear-gradient(115deg,#102a43,#176b72);color:white;margin-bottom:1.2rem}
    .hero-kicker{font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;opacity:.78}
    .hero h1{margin:.25rem 0 .4rem;color:white}.hero p{margin:0;color:#e5f4f4;max-width:850px}
    </style><div class="hero"><div class="hero-kicker">Team 61 · Sasha Grand | Hotel Booking Intelligence</div>
<h1>Booking intelligence</h1><p>Explore ADR, cancellation risk, and booking segments with the integrated project models.</p></div>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Prediction setup")
    task_labels = st.multiselect("Choose prediction tasks", list(TASKS), default=list(TASKS))
    selected_tasks = [TASKS[label] for label in task_labels]
    st.divider()
    selected_models = {}
    for task, title in (("regression", "ADR model"), ("classification", "Cancellation model"), ("clustering", "Segmentation model")):
        if task not in selected_tasks:
            continue
        options = schema["available_models"][task]
        default_model = schema["defaults"][task]
        selected_models[task] = st.selectbox(
            title, options,
            index=options.index(default_model) if default_model in options else 0,
            format_func=lambda model: MODEL_LABELS.get(model, model.replace("_", " ").title()),
            key=f"model_{task}",
        )
    st.caption("Choose a task and model, enter a booking, then predict.")

prediction_tab, results_tab = st.tabs(["Live prediction", "Analysis and comparisons"])
with prediction_tab:
    st.title("Enter booking details")
    booking, submitted = booking_form(schema, defaults)
    if submitted:
        if not selected_tasks:
            st.warning("Choose at least one prediction task in the sidebar.")
        else:
            try:
                predictor = load_predictor()
                with st.spinner("Running the selected model pipelines…"):
                    results = {}
                    if "regression" in selected_tasks:
                        results["regression"] = predictor.predict_regression(booking, model=selected_models["regression"])
                    if "classification" in selected_tasks:
                        results["classification"] = predictor.predict_classification(booking, model=selected_models["classification"])
                    if "clustering" in selected_tasks:
                        results["clustering"] = predictor.predict_clustering(booking, model=selected_models["clustering"])
                show_results(results)
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

    st.divider()
    st.caption("Academic prototype based on historical booking data. Predictions are for demonstration, not operational decisions.")

with results_tab:
    render_project_results()
