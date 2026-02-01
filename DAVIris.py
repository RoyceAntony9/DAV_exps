import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df.describe()
df['sepal length (cm)'].skew()
df['sepal length (cm)'].kurt()
import matplotlib.pyplot as plt

plt.hist(df['sepal length (cm)'])
plt.show()

df.boxplot(column='sepal length (cm)')
plt.show()

plt.scatter(df['sepal length (cm)'], df['petal length (cm)'])
plt.show()
import matplotlib.pyplot as plt

plt.hist(df['sepal length (cm)'])
plt.show()

df.boxplot(column='sepal length (cm)')
plt.show()
df.corr()
plt.scatter(df['sepal length (cm)'], df['petal length (cm)'])
plt.show()
