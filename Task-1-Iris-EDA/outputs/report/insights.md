# Iris Dataset — Exploratory Data Analysis Report

## 1. Dataset Overview

- **Shape:** 150 rows x 5 columns
- **Columns:** sepal_length, sepal_width, petal_length, petal_width, species
- **Missing values:** 0 total across all columns
- **Duplicate rows:** 1
- **Class balance:** 50 samples per species (setosa, versicolor, virginica)

## 2. Statistical Summary by Species

| species    |   ('sepal_length', 'mean') |   ('sepal_length', 'std') |   ('sepal_width', 'mean') |   ('sepal_width', 'std') |   ('petal_length', 'mean') |   ('petal_length', 'std') |   ('petal_width', 'mean') |   ('petal_width', 'std') |
|:-----------|---------------------------:|--------------------------:|--------------------------:|-------------------------:|---------------------------:|--------------------------:|--------------------------:|-------------------------:|
| setosa     |                       5.01 |                      0.35 |                      3.43 |                     0.38 |                       1.46 |                      0.17 |                      0.25 |                     0.11 |
| versicolor |                       5.94 |                      0.52 |                      2.77 |                     0.31 |                       4.26 |                      0.47 |                      1.33 |                     0.2  |
| virginica  |                       6.59 |                      0.64 |                      2.97 |                     0.32 |                       5.55 |                      0.55 |                      2.03 |                     0.27 |

## 3. Correlation Matrix

|              |   sepal_length |   sepal_width |   petal_length |   petal_width |
|:-------------|---------------:|--------------:|---------------:|--------------:|
| sepal_length |           1    |         -0.12 |           0.87 |          0.82 |
| sepal_width  |          -0.12 |          1    |          -0.43 |         -0.37 |
| petal_length |           0.87 |         -0.43 |           1    |          0.96 |
| petal_width  |           0.82 |         -0.37 |           0.96 |          1    |

**Strongest correlation:** `petal_length` and `petal_width`
(r = 0.96), indicating these two
features move together very closely and either could serve as a strong
predictor of the other.

## 4. Outlier Detection (IQR Method)

- **sepal_length**: 0 outlier(s)
- **sepal_width**: 4 outlier(s)
- **petal_length**: 0 outlier(s)
- **petal_width**: 0 outlier(s)

Total outliers detected: **4**. The only notable outliers
typically appear in `sepal_width`, where a handful of *setosa* samples sit
slightly outside the whisker range — this is a natural artifact of the
species' narrower, tightly-clustered petal/sepal geometry rather than a
data quality issue.

## 5. Visualization Insights

### Scatter Plot (Petal Length vs Petal Width)
*Setosa* forms a completely separate, tightly-packed cluster with small
petal dimensions, while *versicolor* and *virginica* overlap partially but
remain distinguishable, with *virginica* skewing toward larger petals.

### Pair Plot
Petal length and petal width are the most discriminative feature pair for
separating all three species. Sepal-based features show much more overlap
between *versicolor* and *virginica*.

### Histograms
`petal_length` and `petal_width` show clear multi-modal distributions
driven by species separation, while `sepal_width` is closer to a single
bell-shaped (normal-like) distribution across the whole dataset.

### Box Plots
*Setosa* has visibly smaller medians and narrower interquartile ranges for
petal measurements. *Virginica* consistently has the highest medians for
petal length, petal width, and sepal length.

### Violin Plots
Confirm the box plot findings while also revealing that *versicolor*'s
petal length distribution is fairly symmetric, whereas *virginica*'s
distribution has a slightly longer upper tail.

### Correlation Heatmap
`petal_length` and `petal_width` are almost perfectly positively correlated
(r ≈ 0.96). `sepal_width` is the only feature with a weak negative
correlation to the other three, meaning wider sepals are mildly associated
with smaller petals overall.

### Count Plot
Confirms the dataset is perfectly balanced with 50 samples per species,
so no class-imbalance correction is needed for any downstream modeling.

## 6. Key Takeaways

1. The Iris dataset has zero missing values and 1 duplicate row(s) — the well-known repeated *virginica* record found in the classic copy of the dataset, which is harmless and needs no special handling for this EDA.
2. Petal measurements (length and width) are far more useful than sepal
   measurements for distinguishing species.
3. *Setosa* is linearly separable from the other two species using petal
   features alone; *versicolor* and *virginica* have partial overlap and
   would need a non-linear or margin-based classifier for perfect
   separation.
4. Outliers are minimal and do not require removal or special treatment.
