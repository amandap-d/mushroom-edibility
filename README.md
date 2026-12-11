# Mushroom Edibility Classification

A simple binary classification project that predicts whether a mushroom is edible or poisonous from its physical characteristics (cap shape, odor, gill color, habitat, etc.), using the UCI Mushroom (Agaricus-Lepiota) dataset.

# Overview

The dataset describes mushrooms with 22 categorical features, and the goal is a binary classification: edible (1) or poisonous (0)

## Walktrough

- Load the data and name the columns for better visualization and understanding
- Convert the target to binary
- Data exploration with bar charts showing the distribution of each feature by class
- Split the data into train and test sets (80/20)
- Use OneHotEncode on the categorical features of the training set
- Train and assess the models Bernoulli Naive Bayes and Random Forest with classification reports

# Dataset

Mushroom [Dataset]. (1981). UCI Machine Learning Repository. https://doi.org/10.24432/C5959T.

# Concepts Practiced

- Exploratory data analysis of categorical features with Matplotlib
- Train/test splitting
- One-hot encoding
- Choosing a model that fits the data type (binary features)
