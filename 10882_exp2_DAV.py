# Experiment 2: Data Visualization using Wine Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from pandas.plotting import parallel_coordinates
from scipy import stats

# -------------------------------
# Load WINE Dataset
# -------------------------------
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['class'] = wine.target

# -------------------------------
# Bar Chart (Average Feature Values)
# -------------------------------
df.iloc[:, :-1].mean().plot(kind='bar', figsize=(10, 5))
plt.title("Average Feature Values (Wine Dataset)")
plt.ylabel("Average Value")
plt.show()

# -------------------------------
# Stacked Bar Chart
# -------------------------------
df.groupby('class').mean().plot(kind='bar', stacked=True, figsize=(10, 5))
plt.title("Stacked Bar Chart (Wine Dataset)")
plt.show()

# -------------------------------
# Line Graph
# -------------------------------
plt.plot(df['alcohol'])
plt.title("Line Graph of Alcohol Content")
plt.xlabel("Index")
plt.ylabel("Alcohol")
plt.show()

# -------------------------------
# Histogram
# -------------------------------
plt.hist(df['color_intensity'], bins=10)
plt.title("Histogram of Color Intensity")
plt.xlabel("Color Intensity")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# Scatter Plot
# -------------------------------
plt.scatter(df['alcohol'], df['color_intensity'], alpha=0.6)
plt.title("Scatter Plot: Alcohol vs Color Intensity")
plt.xlabel("Alcohol")
plt.ylabel("Color Intensity")
plt.show()

# -------------------------------
# Box Plot
# -------------------------------
df.boxplot(column='alcohol', by='class')
plt.title("Box Plot of Alcohol by Class")
plt.suptitle("")
plt.show()

parallel_coordinates(df[['alcohol', 'malic_acid', 'ash',
                          'alcalinity_of_ash', 'magnesium',
                          'total_phenols', 'class']], 'class')
plt.title("Parallel Coordinate Plot")
plt.show()

sns.heatmap(df.iloc[:, :-1].corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

stats.probplot(df['alcohol'], plot=plt)
plt.title("QQ Plot of Alcohol")
plt.show()

sns.violinplot(x='class', y='alcohol', data=df)
plt.title("Violin Plot of Alcohol by Class")
plt.show()

sns.pairplot(df[['alcohol', 'color_intensity', 'hue', 'class']], hue='class')
plt.show()

sns.kdeplot(df['alcohol'], fill=True)
plt.title("KDE Plot of Alcohol")
plt.show()

plt.scatter(
    df['alcohol'],
    df['color_intensity'],
    s=df['proline'] / 5,
    alpha=0.6
)
plt.title("Bubble Chart: Alcohol vs Color Intensity (Size = Proline)")
plt.xlabel("Alcohol")
plt.ylabel("Color Intensity")
plt.show()
