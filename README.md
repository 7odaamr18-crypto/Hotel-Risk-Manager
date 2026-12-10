# Hotel Risk Manager

An end-to-end Machine Learning web application built with **Streamlit** to predict hotel booking cancellations using a **Random Forest** classification pipeline, accompanied by a structured Jupyter Notebook covering data cleaning, EDA, model comparison, error analysis, and SHAP explainability.

## Repository Structure
- `main.py`: Bilingual (English/Arabic) Streamlit web application for booking cancellation prediction, model performance inspection, and project overview.
- `notebook.ipynb`: End-to-end workflow covering problem definition, data cleaning, EDA, feature preprocessing, model benchmarking, evaluation, error analysis, and SHAP explanations.
- `hotel_cleaned.csv`: Cleaned dataset used for training and evaluation.
- `tuned_random_forest.pkl`: Saved trained model artifact.
- `requirements.txt`: Python dependencies required to run the project.

## Local Setup & Launch
```bash
pip install -r requirements.txt
streamlit run main.py
```

## Notes & Limitations
- Ensure input feature names and categories match the training schema.
- Predicted scores should be interpreted as decision-support indicators alongside domain judgment, accounting for historical dataset biases.
