import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the public Titanic teaching dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Clean data
clean = df.drop_duplicates().copy()
clean["age"] = clean["age"].fillna(clean["age"].median())
clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])
clean = clean.drop(columns=["deck"])

print("\nShape after cleaning:", clean.shape)
print("\nMissing values after cleaning:\n", clean.isnull().sum())

# Filter and sort
adults = clean[clean["age"] >= 18]
print("\nAdult passenger count:", len(adults))
print("\nTop 10 fares:\n", clean.sort_values("fare", ascending=False)[["sex", "age", "pclass", "fare", "survived"]].head(10))

# Group and aggregate
class_summary = clean.groupby("pclass", observed=False).agg(
    passengers=("survived", "count"),
    survival_rate=("survived", "mean"),
    average_fare=("fare", "mean")
)
class_summary["survival_rate"] *= 100
print("\nClass summary:\n", class_summary.round(2))

sex_summary = clean.groupby("sex", observed=False)["survived"].mean() * 100
print("\nSurvival rate by sex (%):\n", sex_summary.round(2))

# Relationship analysis
print("\nSurvival rate by sex and class (%):\n",
      (clean.pivot_table(index="sex", columns="pclass", values="survived",
                         aggfunc="mean", observed=False) * 100).round(2))
print("\nNumeric correlation matrix:\n",
      clean[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr().round(2))

# Visualizations
plt.figure(figsize=(8, 5))
plt.hist(clean["age"], bins=25, edgecolor="black")
plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of passengers")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

class_rate = clean.groupby("pclass", observed=False)["survived"].mean() * 100
plt.figure(figsize=(7, 5))
plt.bar(class_rate.index.astype(str), class_rate.values)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger class")
plt.ylabel("Survival rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.show()

sex_rate = clean.groupby("sex", observed=False)["survived"].mean() * 100
plt.figure(figsize=(7, 5))
plt.bar(sex_rate.index, sex_rate.values)
plt.title("Survival Rate by Sex")
plt.xlabel("Sex")
plt.ylabel("Survival rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("survival_by_sex.png")
plt.show()

print(f"\nTotal records after cleaning: {len(clean)}")
print(f"Overall survival rate: {clean['survived'].mean() * 100:.2f}%")
