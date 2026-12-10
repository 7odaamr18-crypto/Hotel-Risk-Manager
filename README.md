
# Hotel Cancellation Risk Manager

## Project Overview

Hotel Cancellation Risk Manager is a Machine Learning project that predicts whether a hotel booking is likely to be canceled.

The system analyzes booking information and uses trained Machine Learning models to estimate cancellation risk.

## Project Objectives

- Analyze hotel booking data.
- Clean and preprocess the dataset.
- Explore patterns and relationships in the data.
- Train multiple Machine Learning models.
- Tune model hyperparameters.
- Evaluate the final model.
- Explain the most important booking features.
- Provide an interactive prediction interface.

## Dataset

The project uses the Hotel Booking Demand dataset.

The cleaned dataset contains 87,010 records and 11 columns.

The prediction target is:

- is_canceled = 0: Booking not canceled.
- is_canceled = 1: Booking canceled.

## Machine Learning Models

The project evaluates:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Random Forest and Logistic Regression are also tuned using hyperparameter search.

The selected final model is Tuned Random Forest.

## Model Evaluation

The final model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Confusion Matrix
- Classification Report

Final test results:

- Accuracy: 74.46%
- Precision: 52.70%
- Recall: 69.27%
- F1 Score: 59.86%

## Explainability

Permutation Importance is used to understand which input features have the greatest impact on the model's F1 score.

## Application Features

The Streamlit application allows users to:

- Enter hotel booking information.
- Predict cancellation risk.
- View cancellation probabilities.
- View model performance metrics.
- Explore feature importance.
- View the confusion matrix.
- Read the classification report.

## Project Files

- main.py: Streamlit application.
- analysis.py: Data analysis and visualization.
- data_audit.py: Dataset quality audit.
- data_review.py: Data investigation.
- clean_dataset.py: Data cleaning.
- train_model.py: Baseline model training.
- tune_models.py: Hyperparameter tuning.
- evaluate_model.py: Final model evaluation.
- explainability.py: Model explainability.
- requirements.txt: Required Python libraries.

## Installation

Install the required libraries:

pip install -r requirements.txt

## Running the Application

Run:

python -m streamlit run main.py

## Main Output Files

- hotel_cleaned.csv
- tuned_random_forest.pkl.gz
- tuned_logistic_regression.pkl
- baseline_model_comparison.csv
- tuned_model_comparison.csv
- test_metrics.csv
- test_classification_report.txt
- test_confusion_matrix.png
- feature_importance.csv
- feature_importance.png

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Conclusion

The project demonstrates how Machine Learning can be used to analyze hotel booking information and predict cancellation risk through an interactive application.


## Deploy on Streamlit Community Cloud

1. Upload this project folder to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create an app and select this repository and branch.
4. Set the main file path to `main.py`.
5. Deploy the app.

### Important deployment notes

- Keep `tuned_random_forest.pkl.gz` in the repository root. The app loads this file to make predictions.
- `requirements.txt` pins scikit-learn to `1.10.0`, the version recorded in the supplied model file. Do not change this version unless the model is re-exported with another scikit-learn version.
- Keep the `assets` folder in the repository; it contains the team photos used on the About page.
- The performance page can display the confusion matrix, feature-importance chart, and classification report if these output files are present. They were not included in the supplied ZIP, so the app will show its existing “File not found” message for those sections until the files are added.
- The Random Forest model is stored as a gzip-compressed joblib file (`tuned_random_forest.pkl.gz`) to keep it below GitHub browser-upload limits.
