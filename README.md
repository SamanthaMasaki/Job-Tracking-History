# Job Opportunities Recommender System

## DSA4060XA – Recommender Systems Individual Project

**Project:** Job Opportunities Recommender System  
**Student:** Samantha Masaki Nyatichi  
**Institution:** United States International University – Africa (USIU-Africa)  
**Project Type:** Individual Academic Project  

---

## 1. Project Overview

The Job Opportunities Recommender System is a personalized recommendation platform designed to recommend relevant job opportunities to candidates based on historical recruitment interactions and job-related information.

The project applies recommender system techniques to recruitment data to explore how data-driven models can support job discovery and improve the process of identifying potentially relevant employment opportunities.

Three recommendation approaches are developed and compared:

1. Popularity-Based Recommendation
2. Content-Based Filtering
3. Truncated Singular Value Decomposition (SVD) Matrix Factorization

The system also includes an interactive Streamlit dashboard through which users can explore job recommendations, compare model performance, inspect the dataset and analyse job-market information.

## 2. Problem Statement

Job seekers may encounter difficulties identifying job opportunities that align with their professional skills, expertise and interests.

Traditional job listing platforms may present large numbers of opportunities without adequately personalizing the results for individual candidates.

This project investigates how recommender system algorithms can use historical candidate-job interactions and job attributes to generate ranked job recommendations.

The objective is to develop, evaluate and demonstrate a system that produces personalized Top-N job recommendations using multiple recommendation approaches.

## 3. Project Objectives

The main objectives are to:

- Understand and prepare a real-world recruitment dataset.
- Explore candidate, job and recruitment interaction patterns.
- Construct a candidate-job interaction matrix.
- Develop a popularity-based recommendation baseline.
- Implement personalized content-based filtering.
- Develop an advanced SVD-based matrix factorization model.
- Evaluate and compare recommendation performance.
- Generate Top 5 and Top 10 job recommendations.
- Develop an interactive Streamlit prototype.
- Examine responsible recommendation considerations and model limitations.

## 4. Dataset Description

This project uses the Job Tracking History (JTH) dataset.

**Dataset source:**  
https://zenodo.org/records/21390581

**Dataset documentation:**  
https://github.com/Aunsiels/JTH

The dataset contains historical recruitment information from professional recruitment processes in France, covering March 2018 to April 2025.

The original data consists of three main files:

| Dataset | Description |
|---|---|
| candidates.csv | Candidate profiles and professional information |
| jobs.csv | Job vacancy information and job attributes |
| history.csv | Historical recruitment interactions and progression stages |

### Dataset Statistics

| Description | Records |
|---|---:|
| Candidate records | 37,554 |
| Job records | 6,011 |
| Recruitment history records | 42,288 |
| Unique candidates in recruitment history | 26,101 |
| Unique jobs in recruitment history | 4,116 |
| Unique candidate-job interactions | 41,308 |

The dataset contains sufficient users, items and interactions for the project requirements.

### Interaction Definition

A candidate-job interaction represents a recorded recruitment relationship between a candidate and a job.

Recruitment progression stages are converted into an ordinal interaction-strength proxy, ranging from 1 to 10.

Higher scores represent further progression through the recruitment process. These scores are not explicit candidate ratings and should not be interpreted as confirmed job suitability or hiring probabilities.

## 5. Data Preparation and Feature Engineering

The project includes data understanding, cleaning, exploratory analysis and feature engineering.

The preparation process includes:

- Loading and inspecting the original datasets.
- Checking missing values and duplicate records.
- Validating candidate and job identifiers.
- Converting recruitment dates into appropriate datetime formats.
- Consolidating repeated candidate-job interactions.
- Mapping recruitment stages to ordinal interaction scores.
- Combining relevant candidate and job attributes.
- Preparing text profiles for content-based filtering.
- Constructing a sparse candidate-job interaction matrix.

### Interaction Matrix

The interaction matrix contains:

- 26,101 candidate users.
- 4,116 job items.
- 41,308 observed candidate-job interactions.

The resulting matrix has a sparsity of approximately **99.96155%**, demonstrating the highly sparse nature of recruitment interaction data.

## 6. Recommendation Models

### 6.1 Popularity-Based Recommendation

The popularity model serves as the baseline recommendation approach.

It ranks jobs using the number of distinct candidates associated with each job in the training data, with total interaction strength used as a tie-breaker.

Jobs already observed in a candidate's training interactions are excluded from that candidate's recommendations.

### 6.2 Content-Based Filtering

The content-based model generates recommendations by comparing candidate profiles with job profiles.

TF-IDF vectorization is used to represent relevant profile information as numerical text features.

Cosine similarity is then used to calculate similarities between candidate and job representations.

The model considers relevant attributes such as:

- Skills
- Expertise areas
- Job categories
- Contract types
- Seniority
- Industry domains
- Remote-work information

Jobs already observed in the candidate's training interactions are excluded.

### 6.3 Advanced Model: Truncated SVD Matrix Factorization

The advanced recommendation approach uses Truncated Singular Value Decomposition (SVD) to factorize the candidate-job interaction matrix.

The model learns lower-dimensional representations of candidates and jobs to estimate their latent relationships.

The implementation uses 50 latent factors.

The resulting candidate-job scores are used to rank unseen job opportunities and generate personalized Top-N recommendations.

This implementation uses Truncated SVD rather than a specialized implicit-feedback ALS algorithm.

## 7. Model Evaluation

The recommendation models are evaluated using ranking and beyond-accuracy metrics.

### Ranking Metrics

- Precision@5 and Precision@10
- Recall@5 and Recall@10
- NDCG@5 and NDCG@10

### Beyond-Accuracy Metrics

- Catalog Coverage
- Novelty
- Intra-list Diversity

The evaluation uses a consistent training and testing split for the three recommendation approaches.

### Model Comparison Results

The following are the recorded Top 10 evaluation results:

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 0.001605 | 0.016050 | 0.007262 |
| Content-Based | 0.006909 | 0.069091 | 0.033542 |
| SVD | 0.012727 | 0.127273 | 0.074240 |

### Key Findings

- **SVD** achieved the strongest ranking performance across the reported Top 10 ranking metrics.
- **Content-Based Filtering** achieved the highest catalog coverage and novelty.
- **Popularity-Based Recommendation** achieved the highest intra-list diversity.

These results demonstrate that recommendation quality involves trade-offs between ranking accuracy, recommendation variety and catalogue exploration.

SVD is the strongest model based on the reported ranking metrics, while content-based filtering provides a useful alternative for broader job discovery.

## 8. Interactive Streamlit Application

The project includes an interactive Streamlit dashboard.

The application provides five main sections:

1. **Project Overview** – Presents project objectives, dataset statistics and system information.
2. **Job Recommendations** – Generates ranked job recommendations for selected candidates using different recommendation models.
3. **Model Performance** – Displays evaluation metrics and compares recommendation approaches.
4. **Dataset Explorer** – Allows users to inspect cleaned datasets, columns and missing-value information.
5. **Job Market Insights** – Provides interactive exploration of job categories, expertise areas, contract types and remote-work information.

The application supports exploration of Top 5 and Top 10 recommendations.

Recommendation scores are ranking scores and should not be interpreted as probabilities of employment or hiring.

## 9. Technology Stack

The project uses the following technologies and libraries:

- Python – Main programming language.
- Pandas – Data manipulation and preparation.
- NumPy – Numerical operations.
- Scikit-learn – TF-IDF, cosine similarity, Truncated SVD and evaluation.
- SciPy – Sparse matrix operations.
- Matplotlib and Seaborn – Exploratory data visualizations.
- Streamlit – Interactive dashboard.
- Jupyter Notebook – Data analysis, modelling and experimentation.

## 10. Project Structure

```text
DSA4060 Job-Recommender/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── 01_data_understanding.ipynb
├── 02_data_cleaning.ipynb
├── 03_exploratory_data_analysis.ipynb
├── 04_feature_engineering.ipynb
├── 05_popularity_baseline.ipynb
├── 06_Content_Based_Filtering.ipynb
├── 07_Advanced_Matrix_Factorization.ipynb
├── 08_Model_Comparison_and_Evaluation.ipynb
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── PROJECT_REPORT.pdf
```

Note: The structure above describes the main project components. Some generated outputs and supporting files may be stored in additional folders.

## 11. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/SamanthaMasaki/Job-Tracking-History.git
```

### Step 2: Navigate to the project folder

```bash
cd "Job-Tracking-History"
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Prepare the dataset

Download the JTH dataset from:

https://zenodo.org/records/21390581

Extract the original candidate, job and recruitment history files into the project's expected raw-data directory.

Run the notebooks in numerical order to perform data preparation, feature engineering, model development and evaluation.

### Step 7: Launch the Streamlit application

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal to access the application.

Note: The application also requires the processed datasets and model evaluation outputs generated during the notebook workflow.

## 12. Responsible Recommendation

Responsible recommendation is an important consideration in recruitment systems.

This project considers:

- **Privacy:** Candidate information should be handled responsibly and should not be exposed unnecessarily.
- **Fairness:** Historical recruitment data may contain biases that influence recommendations.
- **Popularity Bias:** Frequently occurring jobs may receive greater visibility than less common opportunities.
- **Cold Start:** New candidates or jobs may have limited historical interaction information.
- **Diversity:** Recommendation systems should support discovery beyond frequently recommended jobs.
- **Explainability:** Recommendation rankings should be interpreted carefully and their underlying signals should be understood.

The system is intended as an experimental job-discovery and research tool, not an automated hiring or candidate-selection system.

## 13. Limitations

The project has several limitations:

1. The dataset represents historical recruitment activity in France rather than live job vacancies.
2. Recruitment progression stages are used as ordinal interaction-strength proxies rather than explicit candidate ratings.
3. Historical interactions do not establish whether a job was objectively suitable for a candidate.
4. The interaction matrix is highly sparse.
5. The SVD model may be affected by limited historical interaction information.
6. The recommendation models do not guarantee interviews, employment or successful recruitment outcomes.
7. Evaluation results depend on the selected historical train-test methodology.

## 14. Conclusion

This project demonstrates the development and comparison of three recommendation approaches for job opportunities using historical recruitment data.

The implementation progresses from a popularity-based baseline to personalized content-based filtering and advanced Truncated SVD matrix factorization.

The evaluation indicates that SVD achieved the strongest ranking accuracy, while content-based filtering provided broader catalogue coverage and novelty.

The Streamlit prototype brings the recommendation approaches together in an interactive application for exploring job recommendations and model performance.

The project demonstrates how recommender systems can support data-driven job discovery while highlighting the importance of evaluation, explainability, privacy and fairness.

## 15. References

1. Job Tracking History (JTH) Dataset. Zenodo.  
   https://zenodo.org/records/21390581

2. JTH Dataset Documentation and Source Repository.  
   https://github.com/Aunsiels/JTH

3. Scikit-learn Documentation.  
   https://scikit-learn.org/stable/

4. Streamlit Documentation.  
   https://docs.streamlit.io/

5. Pandas Documentation.  
   https://pandas.pydata.org/docs/

---

**Academic Project:** DSA4060XA – Recommender Systems  
**Institution:** United States International University – Africa (USIU-Africa)
