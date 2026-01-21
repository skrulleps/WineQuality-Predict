# Wine Quality Prediction Documentation

This documentation explains the implementation of feature selection in wine quality prediction using three methods: Filter, Wrapper, and Embedded.

## 1. Loading the Dataset
The dataset used is the wine quality dataset loaded with `load_wine()` from `sklearn.datasets`. The dataset contains various features that affect wine quality.

## 2. Feature Selection Methods

### 2.1 Filter Methods
This method uses `SelectKBest` with the `chi2` scoring function to select the two best features from the dataset. Selected features can be viewed using `get_support(indices=True)`.

### 2.2 Wrapper Methods
This method uses RFE (Recursive Feature Elimination) with a `LogisticRegression` model. RFE iteratively removes less important features and selects the two best features. Selected features can also be viewed using `get_support(indices=True)`.

### 2.3 Embedded Methods
This method uses `RandomForestClassifier` to obtain feature importances. Features with importance values above a threshold (e.g., 5%) are selected and stored in a new variable. Selected features can be viewed by printing the feature names and their importance scores.

## 3. Model Evaluation
After feature selection, models are evaluated using accuracy for each feature selection method. Accuracy is calculated by dividing the number of correct predictions by the total number of predictions.

## 4. Results
The accuracy results for each feature selection method are printed for further analysis.
