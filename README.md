<div align="center">

# FM2020 Player Similarity Finder

**Find similar Football Manager 2020 players by attribute profile using K-Nearest Neighbors and cosine similarity.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.3-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-6.5-3F4F75?style=flat&logo=plotly&logoColor=white)](https://plotly.com/python/)

**[Live App](https://fm20similaritytool.streamlit.app/)**

</div>

---

## Overview

Picking squad replacements in Football Manager 2020 by name, club, or some high attribute values makes it easy to miss practical alternatives, especially cheaper options or players who could fit a different role. This Streamlit app searches a 94,000+ player dataset to find players with similar attribute profiles using K-Nearest Neighbors and cosine similarity, then narrows them down with age, transfer value, and wage filters.

Players are compared across 47 in-game attributes using separate goalkeeper and outfield models (`similarity = 1 - cosine_distance`) so you can compare attribute distributions directly and find realistic candidates for your squad budget.

---

## Screenshots

| Similarity Results & Filters | Radar & Attribute Comparison |
| :---: | :---: |
| ![Sidebar filters and similarity results table](assets/screenshots/similarity_results.png) | ![Plotly radar chart and side-by-side player attribute comparison](assets/screenshots/radar_comparison.png) |

---

## Key Features

- **Attribute-Profile Matching:** Uses KNN with cosine distance on scaled player attributes to find similar players including lower-cost options or players in different positions, while excluding the selected player.
- **Role-Specific Models:** Maintains separate outfield and goalkeeper models. Outfield comparisons use outfield attributes, while goalkeeper comparisons use goalkeeper and outfield attributes.
- **Budget & Age Filtering:** Search by player name or club, then filter matches by maximum age, transfer value (£), and weekly wage (£) to focus on realistic targets.
- **Interactive Comparison View:** Select a row in the results table to inspect a 0–20 Plotly radar chart alongside a profile and attribute table for both players.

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

- **ETL & Data Cleaning (`preprocess.py`):** Parses the raw FM2020 HTML export (June 2019 initial-save snapshot, 94,000+ players) via `pandas.read_html` (`html5lib`), drops `Inf` if present, normalizes missing/empty values to `-` or `0` for `Value` and `Wage` (`£`, `K`, `M`, `p/w`), strips unit suffixes (`cm`, `kg`), and outputs `fm2020_players_june_2019.csv`.
- **Role-Specific Feature Scaling & Retrieval:** Scales outfield and goalkeeper attributes separately with `MinMaxScaler` before fitting `NearestNeighbors(metric='cosine')`, retrieves up to 500 nearest neighbors to keep comparisons focused on attribute vector direction, and applies age, value, and wage filters to return the top 10 matches. *(Because features are scaled with `MinMaxScaler`, cosine distance reflects scaled profile direction rather than pure scale invariance.)*
- **Caching & UI Responsiveness:** Uses `@st.cache_data` for CSV loading and scaling, `@st.cache_resource` for model fitting, and `@st.fragment` so selecting a candidate row updates the radar chart and comparison table without rerunning the whole app.

---

## Project Structure

```text
FootballManagerSimilarityTool/
├── preprocess.py                   # HTML export parser and currency/unit cleaner
├── similarity_tool.py              # Streamlit app, KNN matching, and Plotly radar chart
├── fm2020_players_june_2019.csv    # Preprocessed player dataset
├── requirements.txt                # Python dependencies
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
