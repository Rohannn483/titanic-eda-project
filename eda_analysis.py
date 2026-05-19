import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np


# Load dataset
df = pd.read_csv("titanic.csv")

print("\nDataset Shape")
print(df.shape)

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())


# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())


# Summary statistics
print("\nSummary Statistics")
print(df.describe(include="all"))


# Survival count
print("\nSurvival Count")
print(df["Survived"].value_counts())


# Correlation matrix
plt.figure(figsize=(8, 5))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")
plt.savefig("correlation_heatmap.png")

print("\nSaved correlation_heatmap.png")


# Age distribution
plt.figure(figsize=(8, 5))

sns.histplot(df["Age"], bins=10, kde=True)

plt.title("Age Distribution")

plt.savefig("age_distribution.png")

print("Saved age_distribution.png")


# Survival by gender
plt.figure(figsize=(7, 5))

sns.countplot(
    x="Sex",
    hue="Survived",
    data=df
)

plt.title("Survival by Gender")

plt.savefig("survival_by_gender.png")

print("Saved survival_by_gender.png")


# Fare boxplot
plt.figure(figsize=(8, 5))

sns.boxplot(x=df["Fare"])

plt.title("Fare Distribution")

plt.savefig("fare_boxplot.png")

print("Saved fare_boxplot.png")


# Outlier detection
z_scores = np.abs(stats.zscore(df["Fare"]))

outliers = df[z_scores > 2]

print(f"\nFare Outliers Found: {len(outliers)}")


# Crosstab analysis
crosstab = pd.crosstab(
    df["Pclass"],
    df["Survived"],
    normalize="index"
) * 100

print("\nSurvival Percentage by Passenger Class")
print(crosstab)


print("\nEDA Analysis Completed")