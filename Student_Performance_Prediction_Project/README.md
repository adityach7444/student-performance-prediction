# Student Performance Prediction

Python ML mini-project matching the report: synthetic dataset of 1,000 students; six input features; score prediction and Pass/Fail classification.

## Run on Windows
1. Extract this ZIP and open the folder in VS Code.
2. Open Terminal in VS Code.
3. Check Python: `python --version`
4. Install packages: `python -m pip install -r requirements.txt`
5. Train and generate results/charts: `python ml_run.py`
6. Predict a new student in the terminal: `python predict_demo.py`
7. Launch the graphical dashboard: `python -m streamlit run app.py`

## Inputs
Attendance (35-100), daily study hours (0-9), previous marks (20-98), assignment score (10-100), sleep hours (3.5-10), parental support (0-3).

## Outputs
`student_data.csv` and `outputs/` containing metrics, trained models, score distribution, correlation heatmap, actual-vs-predicted graph, confusion matrices and feature importance.

**Important:** The dataset is synthetic and must not be used to make real academic decisions.


## Graphical interface
Run `python -m streamlit run app.py`. The dashboard opens in your browser and provides:
- A student-details form with sliders and a parental-support selector.
- Predicted final score, Pass/Fail result and pass probability.
- Dataset summary and preview.
- Model analysis charts and evaluation metrics.

## Deploy online without using a terminal
See `DEPLOY_WITHOUT_TERMINAL.txt` for the visual GitHub Desktop and Streamlit Community Cloud steps.
The Streamlit app automatically trains the models on first launch if saved model files are absent.
