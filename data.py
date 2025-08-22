import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame
df['species'] = df['target'].apply(lambda x: iris.target_names[x])

print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna()

print("\nDescriptive Statistics:")
print(df.describe())

grouped_means = df.groupby('species').mean()
print("\nAverage measurements per species:")
print(grouped_means)

print("\nObservations:")
print("- Setosa generally has smaller petal measurements.")
print("- Virginica has the largest petals overall.")
print("- Versicolor sits in between, showing a clear separation trend.")

plt.figure(figsize=(8, 5))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length')
plt.plot(df.index, df['petal length (cm)'], label='Petal Length')
plt.title("Line Chart of Sepal vs Petal Length (Index as X-axis)")
plt.xlabel("Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

plt.figure(figsize=(7, 5))
sns.barplot(x='species', y='petal length (cm)', data=df, estimator='mean')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

plt.figure(figsize=(7, 5))
plt.hist(df['sepal length (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(7, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
