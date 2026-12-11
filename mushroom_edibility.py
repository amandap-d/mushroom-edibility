import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
import math
from sklearn.metrics import classification_report
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import RandomForestClassifier

cols = ['edibility', 'cap-shape', 'cap-surface', 'cap-color', 'bruises', 'odor', 'gill-attachment', 'gill-spacing', 'gill-size', 'gill-color', 'stalk-shape', 'stalk-root', 'stalk-surface-above-ring', 'stalk-surface-below-ring', 'stalk-color-above-ring', 'stalk-color-below-ring', 'veil-type', 'veil-color', 'ring-number', 'ring-type', 'spore-print-color', 'population', 'habitat']
mushrooms = pd.read_csv('agaricus-lepiota.data', names = cols)
mushrooms.head()

mushrooms["edibility"] = (mushrooms["edibility"] == "e").astype(int)

mushrooms['edibility'].unique()
mushrooms.shape

n_cols = 4
n_rows = math.ceil(len(cols)/n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize = (16, 4 * n_rows))

for ax, col in zip(axes.flat, cols):
  table = pd.crosstab(mushrooms[col], mushrooms['edibility'])
  table.plot(kind = 'bar', ax = ax, color = ['tab:green', 'tab:red'], legend = False)
  ax.set_title(f'{col} per class')
  ax.set_xlabel(col)
  ax.set_ylabel('Quantity')
  ax.tick_params(axis = 'x', rotation = 0)

axes[0, 0].legend(['Edible (e)', 'Poisonous (p)'])
plt.tight_layout()
plt.show()

X = mushrooms.drop(columns = ['edibility'])
y = mushrooms['edibility']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

cat_columns = X_train.select_dtypes(include = ['object']).columns
encoder = OneHotEncoder(sparse_output = False)

train_encoded = encoder.fit_transform(X_train[cat_columns])
test_encoded = encoder.transform(X_test[cat_columns])

names = encoder.get_feature_names_out(cat_columns)
X_train_final = pd.DataFrame(train_encoded, columns = names, index = X_train.index)
X_test_final = pd.DataFrame(test_encoded, columns = names, index = X_test.index)

berNB_model = BernoulliNB()
berNB_model.fit(X_train_final, y_train)

y_pred = berNB_model.predict(X_test_final)
print(classification_report(y_test, y_pred))

rfc_model = RandomForestClassifier(random_state = 42)
rfc_model.fit(X_train_final, y_train)

y_pred = rfc_model.predict(X_test_final)
print(classification_report(y_test, y_pred))
