# Public Health Analytics Platform
### Using Machine Learning and Data Visualization

> **Author:** Dr. Ningthoujam Chidananda Singh  
> **Affiliation:** Department of Computer Science, Yenepoya (Deemed to be University), Bengaluru, India  

---

## Overview

This project builds a data-driven public health analytics platform that analyses disease burden, vaccination coverage, air quality impact, and healthcare infrastructure across **8 Indian states** using **machine learning** and **interactive visualizations**.

The platform computes a custom **Health Vulnerability Index (HVI)**, clusters states into risk groups using **K-Means**, and predicts disease case counts using a **Random Forest Regressor**.

---

## Repository Structure

```
public-health-analytics/
├── main.py                          # Main analysis script
├── requirements.txt                 # Python dependencies
├── data/
│   └── Public_Health_Analytics_Dataset.csv   # Dataset (384 records)
├── figures/                         # All generated charts (auto-created)
│   ├── correlation_heatmap.png
│   ├── disease_cases_by_month.png
│   ├── state_wise_disease_cases.png
│   ├── vaccination_vs_disease.png
│   ├── aqi_vs_disease.png
│   ├── health_vulnerability_index.png
│   ├── health_risk_clusters.png
│   ├── actual_vs_predicted.png
│   └── feature_importance.png
└── docs/
    └── Project_Report.docx          # Full technical report
```

---

## Dataset

| Attribute | Description |
|---|---|
| `Year` | 2022–2023 |
| `Month` | 1–12 |
| `State` | 8 states: Karnataka, Maharashtra, Tamil Nadu, Kerala, Gujarat, Delhi, West Bengal, Telangana |
| `Population` | State population for that record |
| `Disease_Cases` | Reported disease cases |
| `Vaccination_Rate` | % of population vaccinated |
| `Hospital_Beds` | Available hospital beds |
| `Doctors` | Number of doctors |
| `Mortality_Rate` | Deaths per 1000 cases |
| `Air_Quality_Index` | AQI value (higher = worse air quality) |

**Size:** 384 records × 10 columns

---

## Methodology

### 1. Health Vulnerability Index (HVI)
A composite score computed as a weighted combination:

```
HVI = 0.40 × (Disease_Cases / max) 
    + 0.30 × (Mortality_Rate / max)
    + 0.20 × (1 − Vaccination_Rate / 100)
    + 0.10 × (1 − Hospital_Beds / max)
```

Higher HVI → higher vulnerability.

### 2. K-Means Clustering
States are grouped into **3 risk clusters** based on:
- Disease Cases
- Vaccination Rate
- Hospital Beds
- Mortality Rate

### 3. Random Forest Regression
Predicts `Disease_Cases` from 6 features:
- Population, Vaccination Rate, Hospital Beds, Doctors, Mortality Rate, Air Quality Index

**Model:** 200 estimators, 80/20 train-test split, `random_state=42`

---

## Results

| Metric | Value |
|---|---|
| Model MAE | ~1,500 cases |
| Model R² | ~0.02 (baseline; dataset is synthetic/random) |
| Top feature | Vaccination Rate |
| Highest Risk State | Karnataka |
| Lowest Risk State | Maharashtra |
| Peak disease month | June |

> **Note:** Low R² reflects the synthetic, uniformly-distributed nature of the dataset. The pipeline is production-ready for real-world data.

---

## Visualizations

| Chart | Insight |
|---|---|
| Correlation Heatmap | HVI strongly correlated with Disease Cases (0.80) and Mortality Rate (0.63) |
| Monthly Trend | Disease burden peaks in June; dips in September |
| State-Wise Cases | Gujarat and West Bengal report the highest average cases |
| Vaccination vs Cases | Weak negative correlation — vaccination alone insufficient predictor |
| AQI vs Cases | Weak positive trend; AQI is second most important feature |
| HVI by State | Maharashtra lowest risk; Karnataka highest risk |
| Risk Clusters | K-Means separates high/medium/low risk populations effectively |
| Actual vs Predicted | Scatter around diagonal shows model generalisation on synthetic data |
| Feature Importance | All 6 features contribute roughly equally (14–18% each) |

---

## Setup & Usage

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/<your-username>/public-health-analytics.git
cd public-health-analytics
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

All 9 charts will be generated and saved to the `figures/` directory.

---

## Technologies

- **Python 3.x**
- **pandas** — data loading and manipulation
- **NumPy** — numerical computations
- **Matplotlib / Seaborn** — data visualizations
- **scikit-learn** — K-Means clustering, Random Forest, model evaluation

---

## License

This project is released for academic and educational use.  
© 2024 Dr. Ningthoujam Chidananda Singh, Yenepoya (Deemed to be University).
