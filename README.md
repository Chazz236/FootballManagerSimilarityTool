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

When replacing a player in Football Manager 2020, raw rating alone does not guarantee a good tactical fit. This Streamlit app compares players based on the **shape of their attribute spread** rather than raw stat levels, helping spot similar profiles across the dataset.

Players are represented across 47 in-game attributes, split into separate outfield and goalkeeper feature sets, and matched using `NearestNeighbors` with `cosine` distance (`similarity = 1 - distance`).

---

## Key Features

- **Attribute-Spread Matching:** Uses KNN with cosine distance over scaled player attributes to surface top matches while excluding the selected player.
- **Outfielder vs. Goalkeeper Split:** Separates outfield attributes from goalkeeper and sweeper-keeper attributes so comparisons stay relevant to the role.
- **Budget & Age Filters:** Filter candidate matches by maximum age, transfer value (£), and weekly wage (£).
- **Interactive Comparison View:** Select any row in the results table to inspect an overlapping Plotly radar chart (0–20 scale) and a side-by-side profile and attribute table.
- **Repeatable Snapshot Pipeline:** Refresh the player dataset anytime a save advances by exporting a new HTML file from FM2020 and running `preprocess.py`.

---

## Pipeline & Architecture

```mermaid
flowchart TD
    A[FM2020 HTML Export] --> B[preprocess.py: Parse HTML & Clean Units/Currency]
    B --> C[fm2020_players_june_2019.csv]
    C --> D[load_data: Search Labels + MinMaxScaler Outfield & GK]
    D --> E[train_models: NearestNeighbors metric='cosine']
    E --> F[find_players: Top 500 Neighbors -> Filters -> Top 10]
    F --> G[display @st.fragment: Table -> Plotly Radar & Comparison]
```

---

## Technical Highlights

- **ETL & Snapshot Preprocessing (`preprocess.py`):** Parses raw FM2020 HTML table exports via `pandas.read_html` (`html5lib`), normalizes currency strings (`£`, `K`, `M`, `p/w`) and physical units (`cm`, `kg`), splits player names from nationality tags, and outputs a clean CSV. *(Raw `.html` exports are excluded from Git via `.gitignore` due to file size; a processed CSV is included to run the app immediately.)*
- **Role-Specific Feature Scaling:** Partitions the 47-attribute pool (`attr_cols`) into `outfield_attr` and `gk_attr` (including sweeper-keeper traits) and scales each matrix independently with `MinMaxScaler` before fitting separate `NearestNeighbors` models.
- **Caching & UI Responsiveness:** Uses `@st.cache_data` for CSV loading and scaling, `@st.cache_resource` for model fitting, and `@st.fragment` so clicking a candidate row updates the radar chart and comparison table without rerunning the entire app.

---

## Project Structure

```text
FootballManagerSimilarityTool/
├── preprocess.py                   # HTML export parser and currency/unit cleaner
├── similarity_tool.py              # Streamlit app, KNN matching, and Plotly radar chart
├── fm2020_players_june_2019.csv    # Preprocessed player dataset
├── requirements.txt                # Python dependencies
├── .gitignore                      # Excludes large raw .html exports
└── README.md
```

---

## Getting Started

### Prerequisites
- Python 3.11+
- `fm2020_players_june_2019.csv` in the project root (included)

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

### Refreshing Data from a New Game Save (Optional)

1. Export the player table from FM2020 as an `.html` file and place it in the project root.
2. Update the input filename in `preprocess.py` if needed, then run:

```bash
python preprocess.py
```

3. Restart `streamlit run similarity_tool.py` to load the updated CSV.
