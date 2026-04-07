import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("C:/Users/EC1003/Downloads/ds/data.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# 2. Data Cleaning
df=df.drop_duplicates()

# Handle missing values
df.fillna(df.mean(numeric_only=True),inplace=True)

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(),annot=True,cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

df.hist(figsize=(10,8))
plt.show()

sns.boxplot(data=df)
plt.show()