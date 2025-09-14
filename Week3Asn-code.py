import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from itertools import combinations

# iris
iris_skl = datasets.load_iris()
iris = pd.DataFrame(iris_skl.data, columns=iris_skl.feature_names)
iris.columns = [c.replace(' (cm)','').replace(' ','_') for c in iris.columns]
iris['species'] = [iris_skl.target_names[i] for i in iris_skl.target]


data = {
    "weight": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14,
               4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03, 4.89, 4.32, 4.69,
               6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26],
    "group": ["ctrl"]*10 + ["trt1"]*10 + ["trt2"]*10
}
PlantGrowth = pd.DataFrame(data)

plt.hist(iris['sepal_width'], bins='auto', edgecolor='black')
plt.title("Histogram of Sepal.Width")
plt.xlabel("Sepal.Width (cm)")
plt.ylabel("Frequency")
plt.show()

#based on the graph, I think the median will be higher as it seems that there are more
#more values to the left of the largest column, indicating the mean might skew less than the column
#the median will be higher as it reflects the large column bar.
sepal_mean = iris['sepal_width'].mean()
sepal_median = iris['sepal_width'].median()
print("Sepal.Width mean:", sepal_mean)
print("Sepal.Width median:", sepal_median)

Percentile73 = iris['sepal_width'].quantile(0.73)
print("27% of flowers have Sepal.Width higher than:", Percentile73)


#scatterplots

num_cols = iris.columns[:4]
pairs = list(combinations(num_cols, 2))
for (a,b) in pairs:
    plt.scatter(iris[a], iris[b])
    plt.xlabel(a)
    plt.ylabel(b)
    plt.title(f"{a} vs {b}")
    plt.show()

#strong/weak
corr = iris[num_cols].corr()
print("Correlation Matrix:\n", corr)

abs_corr = corr.abs()
np.fill_diagonal(abs_corr.values, np.nan)
strongest = abs_corr.unstack().idxmax()
weakest = abs_corr.unstack().idxmin()
print("Strongest :", strongest, "=", corr.loc[strongest])
print("Weakest :", weakest, "=", corr.loc[weakest])

#___________plantgrowth_________________________________________________________________________

bins = np.arange(3.3, PlantGrowth['weight'].max()+0.3, 0.3)
plt.hist(PlantGrowth['weight'], bins=bins, edgecolor='black')
plt.title("PlantGrowth Weight Histogram")
plt.xlabel("Weight")
plt.ylabel("Frequency")
plt.show()

#2b
PlantGrowth.boxplot(column='weight', by='group')
plt.title("Boxplots of Weight by Group")
plt.suptitle("")
plt.show()

#2c 
min_trt2 = PlantGrowth[PlantGrowth['group']=="trt2"]['weight'].min()
trt1 = PlantGrowth[PlantGrowth['group']=="trt1"]['weight']
percent = (trt1 < min_trt2).mean() * 100
print("Minimum trt2 weight:", min_trt2)
#2d
print("Percent of trt1 below min(trt2):", percent, "%")

#2e
above_55 = PlantGrowth[PlantGrowth['weight'] > 5.5]
counts = above_55['group'].value_counts()
counts.plot(kind='bar', color=['blue','cyan','orange'])
plt.title("Counts of Group (Weight > 5.5)")
plt.xlabel("Group")
plt.ylabel("Count")
plt.show()