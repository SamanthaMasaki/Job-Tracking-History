
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Job Opportunities Recommender",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

BASELINE_DIR = DATA_DIR / "baseline_outputs"
CONTENT_DIR = DATA_DIR / "content_based_outputs"
SVD_DIR = DATA_DIR / "matrix_factorization_outputs"


# ============================================================
# 2. CUSTOM DASHBOARD STYLING
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .dashboard-title {
        font-size: 32px;
        font-weight: 750;
        color: #12304a;
        margin-bottom: 0;
    }

    .dashboard-subtitle {
        color: #64748b;
        font-size: 15px;
        margin-top: 5px;
    }

    .section-title {
        color: #12304a;
        font-weight: 700;
    }

    .small-note {
        color: #64748b;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATA LOADING
# ============================================================

@st.cache_data
def load_csv(path):
    path = Path(path)

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path, low_memory=False)


@st.cache_data
def load_all_data():

    candidates = load_csv(DATA_DIR / "candidates_cleaned.csv")
    jobs = load_csv(DATA_DIR / "jobs_cleaned.csv")
    history = load_csv(DATA_DIR / "history_cleaned.csv")

    popularity = load_csv(
        BASELINE_DIR / "candidate_popularity_recommendations.csv"
    )

    content = load_csv(
        CONTENT_DIR / "candidate_content_based_recommendations.csv"
    )

    svd = load_csv(
        SVD_DIR / "candidate_svd_recommendations.csv"
    )

    return {
        "candidates": candidates,
        "jobs": jobs,
        "history": history,
        "popularity": popularity,
        "content": content,
        "svd": svd
    }


data = load_all_data()

candidates = data["candidates"]
jobs = data["jobs"]
history = data["history"]

recommendations = {
    "Popularity-Based": data["popularity"],
    "Content-Based": data["content"],
    "Truncated SVD": data["svd"]
}


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def find_column(df, possible_names):

    if df.empty:
        return None

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def format_number(value):

    try:
        return f"{int(value):,}"
    except (ValueError, TypeError):
        return "N/A"


def display_value(value):

    if pd.isna(value):
        return "Not available"

    value = str(value).strip()

    if not value:
        return "Not available"

    return value


def first_available_column(df, possible_names):

    column = find_column(df, possible_names)

    if column is None:
        return None

    return column


def get_job_metadata(job_row):

    fields = [
        ("Job Category", ["job_category", "category"]),
        ("Expertise Area", ["expertise_area", "expertise"]),
        ("Contract Type", ["contract_type"]),
        ("Seniority", ["seniority", "seniority_level"]),
        ("Remote", ["llm_remote_possible", "remote_possible"]),
        ("Skills", ["skills", "required_skills"]),
        ("Experience", ["years_experience", "required_experience"]),
        ("Industry", ["industry_domains", "domains"])
    ]

    output = {}

    for label, names in fields:
        column = find_column(jobs, names)

        if column is not None and column in job_row.index:
            output[label] = display_value(job_row[column])

    return output


# ============================================================
# 5. DATASET STATISTICS
# ============================================================

candidate_id_col = find_column(
    candidates, ["candidate_id", "id"]
)

job_id_col = find_column(
    jobs, ["job_id", "id"]
)

history_candidate_col = find_column(
    history, ["candidate_id"]
)

history_job_col = find_column(
    history, ["job_id"]
)

recommendation_df = recommendations["Popularity-Based"]

rec_candidate_col = find_column(
    recommendation_df, ["candidate_id"]
)

rec_job_col = find_column(
    recommendation_df, ["job_id"]
)


# Actual project interaction statistics
unique_candidates = (
    history[history_candidate_col].nunique()
    if history_candidate_col else 26101
)

unique_jobs = (
    history[history_job_col].nunique()
    if history_job_col else 4116
)

total_interactions = (
    41308
)

possible_interactions = (
    unique_candidates * unique_jobs
)

density = (
    total_interactions / possible_interactions
    if possible_interactions else 0
)

sparsity = 1 - density


# ============================================================
# 6. EVALUATION RESULTS
# ============================================================

evaluation_data = pd.DataFrame([
    {
        "Model": "Popularity-Based",
        "K": 5,
        "Precision": 0.001204,
        "Recall": 0.006019,
        "NDCG": 0.003977,
        "Coverage": 0.001830,
        "Novelty": 8.402773,
        "Diversity": 0.861851
    },
    {
        "Model": "Popularity-Based",
        "K": 10,
        "Precision": 0.001605,
        "Recall": 0.016050,
        "NDCG": 0.007262,
        "Coverage": 0.001830,
        "Novelty": 8.402773,
        "Diversity": 0.861851
    },
    {
        "Model": "Content-Based",
        "K": 5,
        "Precision": 0.007273,
        "Recall": 0.036364,
        "NDCG": 0.023008,
        "Coverage": 0.483946,
        "Novelty": 12.768597,
        "Diversity": 0.296920
    },
    {
        "Model": "Content-Based",
        "K": 10,
        "Precision": 0.006909,
        "Recall": 0.069091,
        "NDCG": 0.033542,
        "Coverage": 0.483946,
        "Novelty": 12.768597,
        "Diversity": 0.296920
    },
    {
        "Model": "Truncated SVD",
        "K": 5,
        "Precision": 0.018082,
        "Recall": 0.090408,
        "NDCG": 0.062333,
        "Coverage": 0.063384,
        "Novelty": 9.884424,
        "Diversity": 0.586019
    },
    {
        "Model": "Truncated SVD",
        "K": 10,
        "Precision": 0.012727,
        "Recall": 0.127273,
        "NDCG": 0.074240,
        "Coverage": 0.063384,
        "Novelty": 9.884424,
        "Diversity": 0.586019
    }
])


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("💼 Job Recommender")

st.sidebar.caption(
    "AI-powered job recommendation and evaluation platform"
)

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Overview",
        "Job Recommendations",
        "Model Performance",
        "Dataset Explorer",
        "Job Market Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.write("**Dataset:** Job Tracking History")
st.sidebar.write("**Models:** 3")
st.sidebar.write("**Interaction records:** 41,308")
st.sidebar.write("**Evaluation candidates:** 7,975")

st.sidebar.divider()

st.sidebar.caption(
    "Academic prototype | Historical French recruitment data"
)


# ============================================================
# 8. HEADER
# ============================================================

st.markdown(
    '<p class="dashboard-title">Job Opportunities Recommender</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="dashboard-subtitle">'
    'An interactive platform for exploring job recommendations, '
    'candidate-job interactions and machine learning performance.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.subheader("Project Overview")

    st.write(
        "This dashboard demonstrates three recommendation approaches "
        "using historical candidate-job interactions and job profile "
        "information."
    )

    # Main KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Candidate Profiles",
        format_number(len(candidates))
    )

    col2.metric(
        "Job Records",
        format_number(len(jobs))
    )

    col3.metric(
        "Unique Interactions",
        format_number(total_interactions)
    )

    col4.metric(
        "Interaction Sparsity",
        f"{sparsity * 100:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Dataset Composition")

        dataset_counts = pd.DataFrame({
            "Dataset": [
                "Candidates",
                "Jobs",
                "Application History",
                "Unique Interactions"
            ],
            "Records": [
                len(candidates),
                len(jobs),
                len(history),
                total_interactions
            ]
        })

        st.bar_chart(
            dataset_counts.set_index("Dataset")
        )

    with right:

        st.markdown("### Interaction Matrix")

        matrix_data = pd.DataFrame({
            "Type": ["Observed", "Missing"],
            "Percentage": [
                density * 100,
                sparsity * 100
            ]
        })

        st.bar_chart(
            matrix_data.set_index("Type")
        )

        st.metric(
            "Interaction Density",
            f"{density * 100:.5f}%"
        )

    st.divider()

    st.markdown("### Recommendation Models")

    model1, model2, model3 = st.columns(3)

    with model1:
        st.markdown("#### 1. Popularity-Based")
        st.write(
            "Ranks jobs using the number of distinct historical "
            "candidate interactions."
        )
        st.caption("Role: Baseline recommendation")

    with model2:
        st.markdown("#### 2. Content-Based")
        st.write(
            "Uses TF-IDF and cosine similarity to compare "
            "candidate and job profile information."
        )
        st.caption("Role: Personalised recommendations")

    with model3:
        st.markdown("#### 3. Truncated SVD")
        st.write(
            "Uses latent factors learned from the candidate-job "
            "interaction matrix to estimate recommendation scores."
        )
        st.caption("Role: Advanced recommendation")

    st.divider()

    st.markdown("### Overall Experimental Findings")

    st.success(
        "Truncated SVD achieved the strongest ranking performance "
        "in this experiment."
    )

    st.write(
        "- SVD achieved the highest Precision, Recall and NDCG."
    )

    st.write(
        "- Content-Based filtering achieved the highest catalogue coverage."
    )

    st.write(
        "- Popularity-Based recommendations achieved the highest "
        "intra-list diversity."
    )

    st.info(
        "These results describe performance on the historical evaluation "
        "dataset. They do not establish real-world hiring success."
    )


# ============================================================
# PAGE 2: JOB RECOMMENDATIONS
# ============================================================

elif page == "Job Recommendations":

    st.subheader("Personalised Job Recommendations")

    st.write(
        "Select a candidate and recommendation approach to explore "
        "the jobs generated by the trained models."
    )

    model_choice = st.selectbox(
        "Select Recommendation Model",
        list(recommendations.keys())
    )

    selected_recommendations = recommendations[model_choice]

    if selected_recommendations.empty:

        st.error(
            f"The recommendation file for {model_choice} was not found."
        )

    else:

        candidate_col = find_column(
            selected_recommendations, ["candidate_id"]
        )

        job_col = find_column(
            selected_recommendations, ["job_id"]
        )

        rank_col = find_column(
            selected_recommendations, ["rank", "recommendation_rank"]
        )

        if candidate_col is None or job_col is None:

            st.error(
                "The recommendation file must contain candidate_id "
                "and job_id columns."
            )

        else:

            candidate_options = sorted(
                selected_recommendations[candidate_col]
                .dropna()
                .unique()
                .tolist(),
                key=lambda x: str(x)
            )

            if not candidate_options:

                st.warning("No candidate recommendations are available.")

            else:

                col1, col2, col3 = st.columns(3)

                with col1:
                    selected_candidate = st.selectbox(
                        "Choose Candidate ID",
                        candidate_options
                    )

                with col2:
                    top_n = st.selectbox(
                        "Number of Recommendations",
                        [5, 10]
                    )

                with col3:
                    st.metric(
                        "Available Candidates",
                        format_number(len(candidate_options))
                    )

                candidate_recs = selected_recommendations[
                    selected_recommendations[candidate_col]
                    == selected_candidate
                ].copy()

                if rank_col is not None:
                    candidate_recs = candidate_recs.sort_values(rank_col)

                candidate_recs = candidate_recs.head(top_n)

                # Optional category filter after merging job details
                if job_id_col and not jobs.empty:

                    job_lookup = jobs.drop_duplicates(
                        subset=[job_id_col]
                    )

                    candidate_recs = candidate_recs.merge(
                        job_lookup,
                        left_on=job_col,
                        right_on=job_id_col,
                        how="left",
                        suffixes=("", "_job")
                    )

                category_col = find_column(
                    candidate_recs,
                    ["job_category", "category"]
                )

                if category_col is not None:

                    categories = sorted(
                        candidate_recs[category_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    selected_categories = st.multiselect(
                        "Filter by Job Category",
                        categories,
                        default=categories
                    )

                    if selected_categories:
                        candidate_recs = candidate_recs[
                            candidate_recs[category_col]
                            .astype(str)
                            .isin(selected_categories)
                        ]

                st.divider()

                st.markdown("### Recommendation Results")

                score_names = [
                    "popularity_count",
                    "similarity_score",
                    "predicted_score"
                ]

                score_col = find_column(
                    candidate_recs, score_names
                )

                if candidate_recs.empty:

                    st.warning(
                        "No recommendations match the selected filters."
                    )

                else:

                    st.metric(
                        "Recommendations Displayed",
                        len(candidate_recs)
                    )

                    for index, (_, row) in enumerate(
                        candidate_recs.iterrows(), start=1
                    ):

                        with st.container(border=True):

                            title_col, score_column = st.columns([4, 1])

                            with title_col:
                                st.markdown(
                                    f"### #{index} — Job "
                                    f"{display_value(row[job_col])}"
                                )

                            with score_column:

                                if score_col is not None:
                                    st.metric(
                                        "Model Score",
                                        f"{row[score_col]:.4f}"
                                        if pd.notna(row[score_col])
                                        else "N/A"
                                    )

                            metadata = get_job_metadata(row)

                            if metadata:

                                meta_cols = st.columns(2)

                                for i, (label, value) in enumerate(
                                    metadata.items()
                                ):
                                    with meta_cols[i % 2]:
                                        st.markdown(
                                            f"**{label}:** {value}"
                                        )

                st.caption(
                    "Recommendations are historical model outputs, "
                    "not live vacancies or verified suitability decisions."
                )


# ============================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.subheader("Recommendation Model Evaluation")

    st.write(
        "Compare the three models using ranking accuracy and "
        "beyond-accuracy evaluation metrics."
    )

    selected_k = st.radio(
        "Select Recommendation Cut-off",
        [5, 10],
        horizontal=True
    )

    filtered_metrics = evaluation_data[
        evaluation_data["K"] == selected_k
    ].copy()

    st.markdown("### Ranking Performance")

    metric_choice = st.selectbox(
        "Choose Metric",
        ["Precision", "Recall", "NDCG"]
    )

    chart_data = filtered_metrics.set_index("Model")[
        [metric_choice]
    ]

    st.bar_chart(chart_data)

    st.dataframe(
        filtered_metrics[
            ["Model", "Precision", "Recall", "NDCG"]
        ].style.format({
            "Precision": "{:.6f}",
            "Recall": "{:.6f}",
            "NDCG": "{:.6f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Beyond-Accuracy Performance")

    beyond_metric = st.selectbox(
        "Choose Beyond-Accuracy Metric",
        ["Coverage", "Novelty", "Diversity"]
    )

    beyond_chart = filtered_metrics.set_index("Model")[
        [beyond_metric]
    ]

    st.bar_chart(beyond_chart)

    st.dataframe(
        filtered_metrics[
            ["Model", "Coverage", "Novelty", "Diversity"]
        ].style.format({
            "Coverage": "{:.6f}",
            "Novelty": "{:.6f}",
            "Diversity": "{:.6f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Complete Model Comparison")

    st.dataframe(
        evaluation_data.sort_values(
            ["K", "Model"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Evaluation Results",
        evaluation_data.to_csv(index=False),
        file_name="job_recommender_model_comparison.csv",
        mime="text/csv"
    )

    st.info(
        "Higher Precision, Recall and NDCG indicate stronger ranking "
        "performance in this evaluation. Coverage, novelty and diversity "
        "measure different aspects of recommendation quality and should "
        "be interpreted separately."
    )


# ============================================================
# PAGE 4: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    st.subheader("Dataset Explorer")

    st.write(
        "Explore the original cleaned datasets used by the recommendation "
        "system."
    )

    dataset_choice = st.selectbox(
        "Choose Dataset",
        ["Candidates", "Jobs", "Application History"]
    )

    dataset_map = {
        "Candidates": candidates,
        "Jobs": jobs,
        "Application History": history
    }

    selected_data = dataset_map[dataset_choice]

    if selected_data.empty:

        st.error(
            "The selected dataset could not be loaded. "
            "Check the data/processed folder."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            format_number(len(selected_data))
        )

        col2.metric(
            "Total Columns",
            format_number(len(selected_data.columns))
        )

        col3.metric(
            "Missing Cells",
            format_number(selected_data.isna().sum().sum())
        )

        st.divider()

        st.markdown("### Data Preview")

        search_text = st.text_input(
            "Search records",
            placeholder="Enter a value to search across the dataset"
        )

        display_data = selected_data.copy()

        if search_text:

            mask = display_data.astype(str).apply(
                lambda column: column.str.contains(
                    search_text,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            display_data = display_data[mask]

        st.dataframe(
            display_data.head(500),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "The preview is limited to 500 rows for display performance."
        )

        st.download_button(
            "Download Selected Dataset",
            selected_data.to_csv(index=False),
            file_name=f"{dataset_choice.lower().replace(' ', '_')}.csv",
            mime="text/csv"
        )

        st.divider()

        st.markdown("### Missing Value Analysis")

        missing = (
            selected_data.isna()
            .sum()
            .reset_index()
        )

        missing.columns = ["Column", "Missing Values"]

        missing["Missing Percentage"] = (
            missing["Missing Values"] /
            len(selected_data) * 100
        )

        missing = missing.sort_values(
            "Missing Percentage",
            ascending=False
        )

        st.dataframe(
            missing,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            missing.head(15).set_index("Column")[
                ["Missing Percentage"]
            ]
        )

        st.divider()

        st.markdown("### Column Information")

        column_info = pd.DataFrame({
            "Column": selected_data.columns,
            "Data Type": [
                str(selected_data[column].dtype)
                for column in selected_data.columns
            ],
            "Non-Missing Values": [
                selected_data[column].count()
                for column in selected_data.columns
            ],
            "Missing Values": [
                selected_data[column].isna().sum()
                for column in selected_data.columns
            ]
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# PAGE 5: JOB MARKET INSIGHTS
# ============================================================

elif page == "Job Market Insights":

    st.subheader("Job Market and Vacancy Insights")

    st.write(
        "Explore the available job records and their characteristics "
        "in the historical dataset."
    )

    if jobs.empty:

        st.error("The cleaned jobs dataset could not be loaded.")

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Job Records",
            format_number(len(jobs))
        )

        category_col = find_column(
            jobs, ["job_category", "category"]
        )

        expertise_col = find_column(
            jobs, ["expertise_area", "expertise"]
        )

        contract_col = find_column(
            jobs, ["contract_type"]
        )

        col2.metric(
            "Job Categories",
            format_number(
                jobs[category_col].nunique()
                if category_col else 0
            )
        )

        col3.metric(
            "Expertise Areas",
            format_number(
                jobs[expertise_col].nunique()
                if expertise_col else 0
            )
        )

        st.divider()

        # Category analysis
        if category_col is not None:

            st.markdown("### Job Category Distribution")

            category_counts = (
                jobs[category_col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .head(15)
                .reset_index()
            )

            category_counts.columns = [
                "Job Category",
                "Number of Jobs"
            ]

            st.bar_chart(
                category_counts.set_index("Job Category")
            )

            st.dataframe(
                category_counts,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # Expertise analysis
        if expertise_col is not None:

            st.markdown("### Expertise Area Distribution")

            expertise_counts = (
                jobs[expertise_col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .head(15)
                .reset_index()
            )

            expertise_counts.columns = [
                "Expertise Area",
                "Number of Jobs"
            ]

            st.bar_chart(
                expertise_counts.set_index("Expertise Area")
            )

        st.divider()

        # Contract analysis
        if contract_col is not None:

            st.markdown("### Contract Type Distribution")

            contract_counts = (
                jobs[contract_col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            contract_counts.columns = [
                "Contract Type",
                "Number of Jobs"
            ]

            st.bar_chart(
                contract_counts.set_index("Contract Type")
            )

        st.divider()

        # Remote work
        remote_col = find_column(
            jobs,
            ["llm_remote_possible", "remote_possible"]
        )

        if remote_col is not None:

            st.markdown("### Remote Work Information")

            remote_counts = (
                jobs[remote_col]
                .fillna("Not specified")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            remote_counts.columns = [
                "Remote Work Value",
                "Number of Jobs"
            ]

            st.bar_chart(
                remote_counts.set_index("Remote Work Value")
            )

        st.divider()

        # Filterable job table
        st.markdown("### Explore Individual Job Records")

        available_filters = []

        for column in [category_col, expertise_col, contract_col]:
            if column is not None:
                available_filters.append(column)

        filtered_jobs = jobs.copy()

        for column in available_filters:

            options = sorted(
                filtered_jobs[column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_values = st.multiselect(
                f"Filter {column}",
                options,
                default=options
            )

            if selected_values:
                filtered_jobs = filtered_jobs[
                    filtered_jobs[column]
                    .astype(str)
                    .isin(selected_values)
                ]

        st.write(
            f"Matching job records: {len(filtered_jobs):,}"
        )

        st.dataframe(
            filtered_jobs.head(500),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Filtered Jobs",
            filtered_jobs.to_csv(index=False),
            file_name="filtered_job_records.csv",
            mime="text/csv"
        )


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()

st.caption(
    "Job Opportunities Recommender System | DSA 4060XA | "
    "Academic project using historical JTH recruitment data."
)

st.caption(
    "This application is a research prototype. It does not provide "
    "live vacancies, hiring decisions or guaranteed job suitability."
)

