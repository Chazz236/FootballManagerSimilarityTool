<div align="center">
    
# FM2020 Player Similarity Finder

**Find similar Football Manager 2020 players by attribute profile using K-Nearest Neighbors and cosine similarity.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.3-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-6.5-3F4F75?style=flat&logo=plotly&logoColor=white)](https://plotly.com/python/)

</div>

## Overview

When replacing a player in Football Manager 2020, raw rating alone doesn't guarantee a good tactical fit. This Streamlit app compares players based on the **shape of their attribute spread** rather than raw stat levels, helping spot similar profiles across the dataset.

Players are represented across 47 in-game attributes, split into separate outfield and goalkeeper feature sets, and matched using `NearestNeighbors` with `cosine` distance (`similarity = 1 - distance`).

---

## Key Features

- **Attribute-Spread Matching:** Uses KNN with cosine distance over scaled player attributes to surface top matches and filter out the selected player.
- **Outfielder vs. Goalkeeper Split:** Separates outfield attributes from goalkeeper and sweeper-keeper attributes so comparisons stay relevant to the role.
- **Budget & Age Filters:** Filter candidate matches by maximum age, transfer value (£), and weekly wage (£).
- **Interactive Comparison View:** Select any row in the results table to inspect an overlapping Plotly radar chart (0–20 scale) and a side-by-side profile/attribute table.

---

## Pipeline & Architecture

```mermaid
flowchart TD
    A[HTML Export: fm2020_players_june_2019.html] --> B[ETL Script: Parse & Clean Fields]
    B --> C[CSV Dataset: fm2020_players_june_2019.csv]
    C --> D[load_data: MinMaxScaler + Search Labels]
    D --> E[train_models: NearestNeighbors metric='cosine']
    E --> F[Streamlit UI: Sidebar Filters + @st.fragment Chart]
```

---

## Technical Highlights

- **Caching & UI Responsiveness:** Uses `@st.cache_data` for CSV loading and scaling, `@st.cache_resource` for fitting the KNN models, and `@st.fragment` so clicking a candidate row updates the radar chart and comparison table without rerunning the whole app.
- **Role-Specific Feature Sets:** Builds `outfield_attr` and `gk_attr` from the 47-attribute pool (`attr_cols`) and scales each group with `MinMaxScaler` before fitting separate `NearestNeighbors` models.
- **Data Prep & Filtering:** Converts raw HTML exports into CSV data, searches over a top-500 neighbor pool (`n_neighbors=500`), applies age/value/wage masks, and returns the top 10 matches.

---

## Project Structure

```text
FootballManagerSimilarityTool/
├── similarity_tool.py              # Streamlit app, KNN matching, and Plotly radar chart
├── fm2020_players_june_2019.csv    # Processed player dataset
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Getting Started

### Prerequisites
- Python 3.11+
- `fm2020_players_june_2019.csv` in the project root

### Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Chazz236/FootballManagerSimilarityTool.git
cd FootballManagerSimilarityTool

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run similarity_tool.py
```
