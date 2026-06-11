import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score

# ==================================================
# OUTPUT FOLDER FOR FIGURES
# ==================================================

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def save_fig(name):
    """Save the current figure into the figures/ folder."""
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print("Saved:", path)

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv("Public_Health_Analytics_Dataset.csv")

print("\nDataset Shape:", df.shape)

# ==================================================
# DATA CLEANING
# ==================================================

print("\nMissing Values")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)

print("\nData Summary")
print(df.describe())

# ==================================================
# HEALTH VULNERABILITY INDEX
# ==================================================

df["HVI"] = (
    (df["Disease_Cases"]/df["Disease_Cases"].max())*0.4 +
    (df["Mortality_Rate"]/df["Mortality_Rate"].max())*0.3 +
    (1 - df["Vaccination_Rate"]/100)*0.2 +
    (1 - df["Hospital_Beds"]/df["Hospital_Beds"].max())*0.1
)

# ==================================================
# CORRELATION HEATMAP
# ==================================================

plt.figure(figsize=(10,6))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
save_fig("correlation_heatmap.png")
plt.show()

# ==================================================
# DISEASE TREND ANALYSIS
# ==================================================

monthly = df.groupby("Month")["Disease_Cases"].mean()

plt.figure(figsize=(10,5))

monthly.plot(
    marker='o',
    linewidth=3
)

plt.title("Average Disease Cases by Month")
plt.ylabel("Cases")
plt.grid(True)

save_fig("disease_cases_by_month.png")
plt.show()

# ==================================================
# STATE WISE ANALYSIS
# ==================================================

state_cases = df.groupby("State")["Disease_Cases"].mean()

plt.figure(figsize=(12,6))

state_cases.sort_values().plot(
    kind='barh'
)

plt.title("State Wise Disease Cases")
plt.xlabel("Average Cases")

save_fig("state_wise_disease_cases.png")
plt.show()

# ==================================================
# VACCINATION IMPACT
# ==================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=df["Vaccination_Rate"],
    y=df["Disease_Cases"]
)

plt.title("Vaccination vs Disease Cases")

save_fig("vaccination_vs_disease.png")
plt.show()

corr = df["Vaccination_Rate"].corr(df["Disease_Cases"])

print("\nVaccination Correlation:", corr)

# ==================================================
# AQI IMPACT ANALYSIS
# ==================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=df["Air_Quality_Index"],
    y=df["Disease_Cases"]
)

plt.title("AQI vs Disease Cases")

save_fig("aqi_vs_disease.png")
plt.show()

aqi_corr = df["Air_Quality_Index"].corr(df["Disease_Cases"])

print("\nAQI Correlation:", aqi_corr)

# ==================================================
# TOP HEALTHY STATES
# ==================================================

ranking = df.groupby("State")["HVI"].mean()

print("\nHealth Ranking")
print(ranking.sort_values())

plt.figure(figsize=(12,6))

ranking.sort_values().plot(
    kind='bar'
)

plt.title("Health Vulnerability Index by State")

save_fig("health_vulnerability_index.png")
plt.show()

# ==================================================
# K-MEANS CLUSTERING
# ==================================================

features = df[
[
'Disease_Cases',
'Vaccination_Rate',
'Hospital_Beds',
'Mortality_Rate'
]
]

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

df['Cluster'] = kmeans.fit_predict(features)

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=df['Vaccination_Rate'],
    y=df['Disease_Cases'],
    hue=df['Cluster'],
    palette='Set1'
)

plt.title("Health Risk Clusters")

save_fig("health_risk_clusters.png")
plt.show()

# ==================================================
# MACHINE LEARNING
# ==================================================

X = df[
[
'Population',
'Vaccination_Rate',
'Hospital_Beds',
'Doctors',
'Mortality_Rate',
'Air_Quality_Index'
]
]

y = df['Disease_Cases']

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train,y_train)

pred = model.predict(X_test)

print("\nModel Performance")

print("MAE:",
      mean_absolute_error(y_test,pred))

print("R2 Score:",
      r2_score(y_test,pred))

# ==================================================
# ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(10,6))

plt.scatter(
    y_test,
    pred
)

plt.xlabel("Actual Cases")
plt.ylabel("Predicted Cases")

plt.title("Actual vs Predicted Disease Cases")

save_fig("actual_vs_predicted.png")
plt.show()

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

plt.figure(figsize=(10,6))

importance.sort_values().plot(
    kind='barh'
)

plt.title("Feature Importance")

save_fig("feature_importance.png")
plt.show()

# ==================================================
# FINAL INSIGHTS
# ==================================================

print("\n========== PROJECT INSIGHTS ==========")

print("Total Records:",len(df))

print("Average Disease Cases:",
      round(df["Disease_Cases"].mean(),2))

print("Average Vaccination:",
      round(df["Vaccination_Rate"].mean(),2))

print("Average Mortality:",
      round(df["Mortality_Rate"].mean(),2))

print("Highest Risk State:",
      ranking.idxmax())

print("Lowest Risk State:",
      ranking.idxmin())

print("\nAll charts saved in the '{}' folder.".format(FIG_DIR))
print("======================================")