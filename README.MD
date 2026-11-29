# Support Vector Machine (SVM) Classification Project

## 1. Project Overview

This project implements a Support Vector Machine (SVM) classification model using Python and Scikit-learn.

The practical demonstrates how a machine learning model can learn patterns from data and use those patterns to classify unseen samples.

The project uses the Breast Cancer Wisconsin dataset available through Scikit-learn as an educational classification dataset.

### Objectives

- Understand the theory behind Support Vector Machines.
- Explore and prepare a dataset for machine learning.
- Separate features and target labels.
- Split data into training and testing sets.
- Apply feature scaling.
- Train an SVM classification model.
- Generate predictions.
- Evaluate model performance.
- Visualize decision boundaries.
- Compare different SVM kernels.
- Experiment with C and Gamma.
- Use Grid Search and Cross-Validation for hyperparameter tuning.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Interactive environment for experiments |
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning algorithms, preprocessing and evaluation |

---

## 3. What is Machine Learning?

Machine Learning is a branch of Artificial Intelligence in which computers learn patterns from data and use those patterns to make predictions or decisions.

Instead of manually programming every rule, we provide data to a learning algorithm.

For example, a classification model can learn to classify data into categories based on previously observed examples.

### Types of Machine Learning

- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

SVM is primarily a supervised learning algorithm.

---

## 4. What is Support Vector Machine?

Support Vector Machine is a supervised machine learning algorithm commonly used for classification and also for regression.

SVM attempts to find a decision boundary that separates different classes of data.

This decision boundary is called a hyperplane.

### Example

Suppose we have two classes of data:

- Class A
- Class B

The SVM algorithm attempts to find a boundary that separates the two classes while maximizing the margin between the boundary and the nearest training samples.

### What is a Hyperplane?

A hyperplane is a decision boundary used to separate classes.

In two dimensions, it is a line.

In three dimensions, it is a plane.

In higher dimensions, it is called a hyperplane.

The mathematical representation of a hyperplane is:

$$[
w^Tx+b=0
]$$

Where:

- $$(w)$$represents the weight vector.
- $$(x)$$represents the input features.
- $$(b)$$ represents the bias.
- $$(w^Tx)$$ represents the dot product.

The model uses this boundary to determine which side of the boundary a sample falls on.

### What are Support Vectors?

Support vectors are training samples that lie closest to the decision boundary or influence the boundary most strongly.

They help determine the position of the boundary and the margin.

The decision boundary is influenced by these important samples.

### What is the Margin?

The margin is the distance between the decision boundary and the closest samples from the different classes.

SVM attempts to maximize this margin, subject to the selected optimization constraints.

A larger margin can help the model generalize, although it does not guarantee better performance.

---

## 5. Hard Margin and Soft Margin SVM

### Hard Margin SVM

Hard Margin SVM attempts to separate the training data perfectly.

It assumes that the data can be separated without classification errors.

Its optimization objective is:

$$[
\min_{w,b}\frac{1}{2}\|w\|^2
]$$

Subject to:

$$[
y_i(w^Tx_i+b)\geq1
]$$

Hard-margin SVM is sensitive to data that cannot be cleanly separated and to outliers.

### Soft Margin SVM

Soft Margin SVM allows some training samples to violate the margin constraints.

It introduces slack variables, commonly represented by \(\xi_i\).

The optimization problem becomes:

\[
\min_{w,b,\xi}
\frac{1}{2}\|w\|^2+C\sum_i\xi_i
\]

Subject to:

\[
y_i(w^Tx_i+b)\geq1-\xi_i
\]

\[
\xi_i\geq0
\]

The parameter C controls how strongly margin violations are penalized.

Soft-margin SVM is more flexible than hard-margin SVM.

---

## 6. The C Parameter

C is a regularization parameter.

It controls the trade-off between margin size and the penalty for training errors or margin violations.

### Low C

- Penalizes violations less strongly.
- Encourages a wider margin, all else being equal.
- May allow more training errors.
- May result in underfitting.

### High C

- Penalizes violations more strongly.
- Attempts to fit the training data more closely.
- May produce a narrower margin.
- Can increase the risk of overfitting.

These are tendencies rather than guaranteed outcomes.

---

## 7. Hinge Loss

Hinge Loss is a loss function commonly associated with SVM classification.

For a binary label \(y\in\{-1,+1\}\) and prediction score \(f(x)\):

\[
L(y,f(x))=\max(0,1-yf(x))
\]

The loss is zero when the sample is correctly classified with a sufficient margin.

It becomes positive when the sample violates the margin requirement.

Hinge loss encourages the model to correctly classify samples while maintaining a margin.

---

## 8. Kernel Trick

Sometimes data cannot be separated effectively using a straight line in its original feature space.

Kernels allow SVM to model more complex relationships.

A kernel function calculates similarity between samples in a way that can correspond to a higher-dimensional feature representation, without explicitly computing that representation in many cases.

### Linear Kernel

The linear kernel creates a linear decision boundary.

\[
K(x,x')=x^Tx'
\]

It is useful when a linear separation is appropriate.

### Polynomial Kernel

The polynomial kernel can model polynomial relationships.

A common form is:

\[
K(x,x')=(\gamma x^Tx'+r)^d
\]

Where:

- \(\gamma\) controls scaling.
- \(r\) is a constant.
- \(d\) is the degree of the polynomial.

### RBF Kernel

The Radial Basis Function kernel is a popular nonlinear kernel.

\[
K(x,x')=\exp(-\gamma\|x-x'\|^2)
\]

It can model flexible nonlinear boundaries.

### Sigmoid Kernel

The sigmoid kernel resembles a form of activation function used in certain neural network models.

\[
K(x,x')=\tanh(\gamma x^Tx'+r)
\]

It is less commonly used in general-purpose SVM applications than Linear and RBF kernels.

---

## 9. Gamma Parameter

Gamma is a kernel parameter used by kernels such as RBF.

It influences how far the influence of an individual training sample extends.

### Low Gamma

- Broader influence of training samples.
- May create smoother boundaries.
- May result in underfitting if too low.

### High Gamma

- More localized influence of training samples.
- May create more complex boundaries.
- May result in overfitting if too high.

The effect depends on the dataset, C and other model settings.

---

## 10. Feature Scaling

Feature scaling transforms numerical features so that they have comparable scales.

This is important for SVM because it uses distances and optimization involving feature magnitudes.

Without scaling, features with large numerical ranges can disproportionately influence the model.

### StandardScaler

StandardScaler standardizes each feature using the mean and standard deviation.

\[
z=\frac{x-\mu}{\sigma}
\]

Where:

- \(x\) is the original value.
- \(\mu\) is the mean.
- \(\sigma\) is the standard deviation.
- \(z\) is the standardized value.

After transformation, features are approximately centered around zero with a standard deviation of one, assuming nonconstant features.

The scaler is fitted on training data and then applied to testing data.

This helps prevent data leakage.

---

## 11. Dataset Used

The project uses the Breast Cancer Wisconsin dataset available through Scikit-learn.

The dataset contains:

- 569 observations.
- 30 numerical features.
- 1 target column.

The original target labels are:

| Target | Dataset label |
|---|---|
| 0 | Malignant |
| 1 | Benign |

This dataset is used strictly for educational machine learning practice and is not intended for medical diagnosis.

---

## 12. Project Implementation

### Step 1: Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
```

Explanation:

- `numpy` supports numerical operations.
- `pandas` supports data manipulation.
- `matplotlib.pyplot` allows visualization.
- `load_breast_cancer` loads the dataset.

### Step 2: Load the Dataset

```python
dataset = load_breast_cancer()

df = pd.DataFrame(dataset.data, columns=dataset.feature_names)

df["target"] = dataset.target

print("Dataset loaded successfully!")
```

Explanation:

- `load_breast_cancer()` loads the dataset.
- `dataset.data` contains the feature values.
- `dataset.feature_names` contains the feature names.
- `pd.DataFrame()` converts the features into a tabular format.
- `df["target"]` adds the target labels.

### Step 3: Explore the Dataset

```python
df.head()
```

Displays the first five rows.

```python
df.shape
```

Displays the number of rows and columns.

Expected shape:

```text
(569, 31)
```

```python
df.columns
```

Displays the column names.

```python
df["target"].value_counts()
```

Displays the number of samples belonging to each target class.

Exploration helps us understand the structure and contents of the dataset.

### Step 4: Separate Features and Target

```python
X = df.drop("target", axis=1)
y = df["target"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)
```

Explanation:

- `X` contains the feature columns.
- `y` contains the target labels.
- `drop()` removes the target from the feature data.
- `axis=1` specifies that a column is being removed.

The model should learn from the features rather than being given the target as an input feature.

### Step 5: Split the Dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
```

Explanation:

- `train_test_split()` divides the data.
- `test_size=0.2` reserves 20% for testing.
- `random_state=42` makes the split reproducible.
- `stratify=y` preserves approximately the same class proportions.

Training data is used for learning.

Testing data is used for evaluation.

### Step 6: Import Scaling and SVM Tools

```python
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
```

Explanation:

- `StandardScaler` performs feature scaling.
- `SVC` implements Support Vector Classification.
- `Pipeline` combines preprocessing and model training into one workflow.

### Step 7: Create the SVM Pipeline

```python
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="linear", C=1))
])
```

Explanation:

The pipeline contains two steps:

1. `scaler`: standardizes the features.
2. `svm`: trains the SVM classifier.

The selected kernel is linear.

The selected C value is 1.

The pipeline ensures that the scaler is fitted using training data during the model's training process.

### Step 8: Train the Model

```python
svm_model.fit(X_train, y_train)

print("Model trained successfully!")
```

Explanation:

`fit()` trains the model.

During pipeline training:

1. The scaler learns the training feature means and standard deviations.
2. The training data is scaled.
3. The SVM learns its decision boundary.

### Step 9: Make Predictions

```python
y_pred = svm_model.predict(X_test)

print("Predictions made successfully!")
```

Explanation:

`predict()` uses the trained model to generate predicted labels for the testing samples.

### Step 10: View Predictions

```python
print("Predicted labels:", y_pred[:10])
print("Actual labels:   ", y_test.iloc[:10].values)
```

Explanation:

- `y_pred[:10]` displays the first ten predictions.
- `y_test.iloc[:10].values` displays the corresponding actual labels.

Comparing these values helps us inspect individual predictions.

### Step 11: Calculate Accuracy

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy percentage:", accuracy * 100, "%")
```

Accuracy measures the proportion of correct predictions.

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

### Step 12: Classification Report

```python
from sklearn.metrics import classification_report

print(classification_report(
    y_test,
    y_pred,
    target_names=dataset.target_names
))
```

The classification report displays:

- Precision.
- Recall.
- F1-score.
- Support.

These metrics help evaluate the performance of the model for each class.

### Step 13: Confusion Matrix

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=dataset.target_names
)

display.plot(cmap="Blues")
plt.title("SVM Confusion Matrix")
plt.show()
```

Explanation:

- `confusion_matrix()` compares actual and predicted labels.
- `ConfusionMatrixDisplay()` prepares the visualization.
- `plot()` displays the matrix.

The diagonal represents correct predictions.

The off-diagonal cells represent incorrect predictions.

### Step 14: Visualize Two Features

```python
X_vis = df[["mean radius", "mean texture"]]
y_vis = df["target"]

print("Visualization data prepared!")
```

Explanation:

We select only two features so that the data can be displayed on a two-dimensional graph.

This visualization is separate from the full-feature model.

### Step 15: Split the Visualization Dataset

```python
X_vis_train, X_vis_test, y_vis_train, y_vis_test = train_test_split(
    X_vis, y_vis, test_size=0.2, random_state=42, stratify=y_vis
)

print("Visualization data split successfully!")
```

Explanation:

The two-feature dataset is divided into training and testing sets.

This allows us to visualize models trained using those two features.

### Step 16: Train Three Kernels

```python
kernels = ["linear", "rbf", "poly"]

models = {}

for kernel in kernels:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel, C=1))
    ])

    model.fit(X_vis_train, y_vis_train)
    models[kernel] = model

print("All three models trained!")
```

Explanation:

- `kernels` contains the three kernel choices.
- `models` stores the trained models.
- The loop trains one model for each kernel.
- The trained model is stored using the kernel name as the dictionary key.

### Step 17: Compare Kernel Accuracy

```python
from sklearn.metrics import accuracy_score

for kernel, model in models.items():
    predictions = model.predict(X_vis_test)
    accuracy = accuracy_score(y_vis_test, predictions)

    print(f"{kernel} kernel accuracy: {accuracy:.4f}")
```

Explanation:

Each model predicts the testing labels.

The accuracy of each model is calculated and displayed.

This provides a basic comparison of the kernels using the same two features and test split.

### Step 18: Visualize Decision Boundaries

```python
from sklearn.inspection import DecisionBoundaryDisplay

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, kernel in zip(axes, kernels):
    model = models[kernel]

    DecisionBoundaryDisplay.from_estimator(
        model,
        X_vis,
        response_method="predict",
        ax=ax,
        xlabel="Mean Radius",
        ylabel="Mean Texture",
        alpha=0.4
    )

    ax.scatter(
        X_vis_train["mean radius"],
        X_vis_train["mean texture"],
        c=y_vis_train,
        edgecolors="black",
        s=25
    )

    ax.set_title(f"{kernel.capitalize()} Kernel")

plt.tight_layout()
plt.show()
```

Explanation:

- `plt.subplots()` creates three plots.
- `DecisionBoundaryDisplay.from_estimator()` displays the predicted regions.
- `ax.scatter()` plots the training samples.
- `ax.set_title()` labels each graph.
- `plt.tight_layout()` adjusts the spacing.

This visualization helps demonstrate how different kernels can produce different decision boundaries.

### Step 19: Experiment with C

```python
C_values = [0.01, 1, 100]

for C_value in C_values:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=C_value))
    ])

    model.fit(X_vis_train, y_vis_train)

    train_accuracy = model.score(X_vis_train, y_vis_train)
    test_accuracy = model.score(X_vis_test, y_vis_test)

    print(f"C = {C_value}")
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Testing accuracy: {test_accuracy:.4f}")
    print("-" * 30)
```

Explanation:

The loop trains a new RBF SVM for each C value.

`model.score()` returns accuracy for the supplied data.

The training and testing scores are compared to observe how C influences the model.

### Step 20: Experiment with Gamma

```python
gamma_values = [0.01, 1, 100]

for gamma_value in gamma_values:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1, gamma=gamma_value))
    ])

    model.fit(X_vis_train, y_vis_train)

    train_accuracy = model.score(X_vis_train, y_vis_train)
    test_accuracy = model.score(X_vis_test, y_vis_test)

    print(f"Gamma = {gamma_value}")
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Testing accuracy: {test_accuracy:.4f}")
    print("-" * 30)
```

Explanation:

The loop tests three gamma values.

Gamma influences the locality of the influence of individual training samples in the RBF kernel.

The training and testing scores help us observe how changing gamma affects the model.

### Step 21: Visualize Gamma

```python
gamma_values = [0.01, 1, 100]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, gamma_value in zip(axes, gamma_values):

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1, gamma=gamma_value))
    ])

    model.fit(X_vis_train, y_vis_train)

    DecisionBoundaryDisplay.from_estimator(
        model,
        X_vis,
        response_method="predict",
        ax=ax,
        xlabel="Mean Radius",
        ylabel="Mean Texture",
        alpha=0.4
    )

    ax.scatter(
        X_vis_train["mean radius"],
        X_vis_train["mean texture"],
        c=y_vis_train,
        edgecolors="black",
        s=25
    )

    ax.set_title(f"Gamma = {gamma_value}")

plt.tight_layout()
plt.show()
```

Explanation:

Each graph displays a model trained with a different gamma value.

The visual comparison helps illustrate how gamma changes the model's decision regions.

### Step 22: Grid Search

Grid Search automatically evaluates a predefined collection of hyperparameter combinations.

```python
from sklearn.model_selection import GridSearchCV
```

This imports Grid Search.

### Step 23: Define the Parameter Grid

```python
param_grid = {
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.01, 0.1, 1]
}
```

Explanation:

The dictionary specifies the combinations to test.

The `svm__` prefix refers to the SVM step inside the pipeline.

### Step 24: Configure Grid Search

```python
grid_search = GridSearchCV(
    estimator=svm_model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
```

Explanation:

- `estimator`: the pipeline being tuned.
- `param_grid`: the hyperparameter values.
- `cv=5`: five-fold cross-validation.
- `scoring="accuracy"`: accuracy is used to compare configurations.
- `n_jobs=-1`: uses available processing cores where supported.

### Step 25: Run Grid Search

```python
grid_search.fit(X_train, y_train)

print("Grid Search completed!")
```

Explanation:

Grid Search trains and evaluates the specified configurations using cross-validation.

It selects the configuration with the best average cross-validation score.

### Step 26: Display the Best Parameters

```python
print("Best parameters:")
print(grid_search.best_params_)
```

Explanation:

`best_params_` returns the selected hyperparameter combination.

### Step 27: Display the Best Cross-Validation Score

```python
print("Best CV accuracy:", grid_search.best_score_)
print("Best CV percentage:", grid_search.best_score_ * 100, "%")
```

Explanation:

`best_score_` represents the best average score achieved during the cross-validation search.

### Step 28: Evaluate the Tuned Model

```python
best_model = grid_search.best_estimator_

y_tuned_pred = best_model.predict(X_test)

tuned_accuracy = accuracy_score(y_test, y_tuned_pred)

print("Tuned model accuracy:", tuned_accuracy)
print("Tuned model percentage:", tuned_accuracy * 100, "%")
```

Explanation:

- `best_estimator_` retrieves the selected pipeline.
- `predict()` generates predictions on the held-out test data.
- `accuracy_score()` calculates the test accuracy.

The test set was not used to select the hyperparameters.

### Step 29: Compare Models

```python
from sklearn.metrics import precision_score, recall_score, f1_score

experiment_models = {
    "Linear": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="linear", C=1))
    ]),
    
    "RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1, gamma="scale"))
    ]),
    
    "Polynomial": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="poly", C=1))
    ]),
    
    "Tuned SVM": best_model
}

results = []

for name, model in experiment_models.items():
    
    if name != "Tuned SVM":
        model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions)
    })

results_df = pd.DataFrame(results)

results_df
```

Explanation:

This experiment compares four model configurations.

Each model is evaluated using the same testing data.

The metrics are collected in a list and converted into a DataFrame.

### Step 30: Sort Models

```python
results_df.sort_values(by="Accuracy", ascending=False)
```

Explanation:

This sorts the models from highest to lowest accuracy.

### Step 31: Visualize the Accuracy Comparison

```python
plt.figure(figsize=(10, 5))

plt.bar(results_df["Model"], results_df["Accuracy"])

plt.title("SVM Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.xticks(rotation=20)
plt.show()
```

Explanation:

- `plt.figure()` creates the plotting area.
- `plt.bar()` creates the bar chart.
- `plt.title()` adds a title.
- `plt.xlabel()` and `plt.ylabel()` label the axes.
- `plt.ylim(0, 1)` sets the vertical scale.
- `plt.xticks()` rotates the model names.
- `plt.show()` displays the chart.

---

## 13. Evaluation Metrics

### Accuracy

Measures the proportion of predictions that are correct.

### Precision

Precision measures how many predicted positive samples were actually positive.

\[
Precision=\frac{TP}{TP+FP}
\]

Where:

- TP = True Positives.
- FP = False Positives.

### Recall

Recall measures how many actual positive samples were correctly identified.

\[
Recall=\frac{TP}{TP+FN}
\]

Where:

- FN = False Negatives.

### F1-Score

The F1-score is the harmonic mean of precision and recall.

\[
F1=2\frac{Precision\times Recall}{Precision+Recall}
\]

### Confusion Matrix

A confusion matrix summarizes the counts of correct and incorrect predictions across classes.

It helps identify the types of classification errors made by a model.

---

## 14. Cross-Validation

Cross-Validation evaluates a model using multiple training and validation splits.

In five-fold cross-validation:

1. The training data is divided into five folds.
2. Four folds are used for training.
3. One fold is used for validation.
4. The process is repeated five times.
5. The scores are averaged.

Cross-Validation is useful for model selection and estimating performance more robustly than a single training-validation split.

---

## 15. Limitations of SVM

- SVM can be computationally expensive on large datasets.
- It requires careful hyperparameter tuning.
- Feature scaling is often important.
- Selecting an appropriate kernel may be difficult.
- Nonlinear SVM models may be harder to interpret.
- Performance depends on data quality and the chosen features.
- SVM is not automatically suitable for every classification problem.

---

## 16. Conclusion

This project demonstrates a complete educational machine learning workflow using Support Vector Machines.

The practical covered data exploration, feature preparation, train-test splitting, feature scaling, model training, predictions, evaluation, kernel comparison, hyperparameter experiments and Grid Search.

The project illustrates how SVM uses decision boundaries, support vectors, margins and kernel functions to classify data.

It also demonstrates why model evaluation and hyperparameter tuning are important parts of machine learning.

This project is intended for educational purposes only and is not a medical diagnostic application.

---

## 17. Future Improvements

Possible extensions include:

- Experiment with additional datasets.
- Compare SVM with Random Forest, Logistic Regression and K-Nearest Neighbors.
- Investigate other feature selection techniques.
- Use additional cross-validation strategies.
- Explore different scoring metrics.
- Build a small application that demonstrates classification using a trained model.
- Investigate the computational performance of SVM on larger datasets.
