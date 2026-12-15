# Hotel Risk Manager

A bilingual (English/Arabic) Streamlit application for estimating hotel booking cancellation risk with a tuned Random Forest pipeline.

## Main Features

- Booking cancellation probability and risk classification.
- Rule-based business recommendations in English and Arabic.
- Model performance metrics and feature-importance display when generated artifacts are available.
- Demonstration data-drift monitoring using PSI.
- Black and champagne-gold interface.

## Repository Structure

- `main.py`: Streamlit application.
- `tuned_random_forest.pkl.gz`: compressed trained Random Forest model used by the app.
- `recommendation_engine.py`: bilingual booking recommendations.
- `monitoring.py`: creates PSI monitoring outputs from the historical cleaned dataset.
- `hotel_cleaned.csv`: cleaned training and monitoring dataset.
- `assets/`: developer profile images.
- `requirements.txt`: runtime dependencies.

## Run Locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

## Generate Optional Reports

The monitoring page reads the report files created by:

```bash
python monitoring.py
```

To generate the model evaluation and explainability artifacts, run the corresponding scripts after installing the dependencies:

```bash
python evaluate_model.py
python explainability.py
```

## Deployment

Deploy `main.py` from the repository root on Streamlit Community Cloud. The app loads the compressed model and profile images using paths relative to the project directory.

## Important Notes

- The monitoring script compares two reproducible samples from the historical cleaned dataset. It is a demonstration, not a live production feed.
- Model probabilities are estimates for decision support, not guarantees.
- Guest contact details entered into the app are displayed for the current analysis only and are not stored by this application.
