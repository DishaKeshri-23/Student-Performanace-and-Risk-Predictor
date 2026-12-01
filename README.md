# Student Performance & Risk Predictor

A complete, VS Code-ready machine learning project that predicts:
1. **Expected Final Score (`0–100`) & Letter Grade** (Regression)
2. **Academic Risk Level (`Low`, `Medium`, `High`)** with class probabilities, key risk drivers, and intervention recommendations (Classification)

## Project Structure

```text
student-performance-risk-predictor/
├── .vscode/                    # VS Code settings, debugger launch configs, recommended extensions
├── data/raw/                   # Synthetic student dataset CSV
├── models/                     # Saved scikit-learn pipelines (.joblib) and evaluation metadata
├── reports/                    # Evaluation summary plots (actual vs predicted, confusion matrix, feature importance)
├── notebooks/exploration.ipynb # Exploratory data analysis & model testing notebook
├── src/
│   ├── config.py               # Feature definitions, paths, and bounds
│   ├── data_generator.py       # Synthetic student data generator
│   ├── preprocessing.py        # Feature engineering + ColumnTransformer (imputation, scaling, encoding)
│   ├── train.py                # 5-fold CV model selection (Ridge/RF/GB & LogReg/RF/GB) + evaluation
│   └── predict.py              # Single/batch predictor + risk factor diagnostics + CLI
├── tests/test_pipeline.py      # Unit tests for data, preprocessing, training, and inference
├── app.py                      # Local interactive web dashboard (uses built-in Python http.server)
├── main.py                     # Unified CLI entrypoint
└── requirements.txt
```

## Open in VS Code

1. Open VS Code and click **File -> Open Folder...** -> select `D:\ML Projects\student-performance-risk-predictor`.
2. Install the recommended Python/Jupyter extensions when prompted (or from `.vscode/extensions.json`).
3. Use **Run and Debug (`F5`)** with the preconfigured targets (`Train Models`, `Predict (Interactive CLI)`, `Run Web Dashboard`) or run commands in the integrated terminal.

## Quickstart Commands

```powershell
# 1. (Optional) Install dependencies if using a fresh virtual environment
pip install -r requirements.txt

# 2. Generate dataset (2,000 students)
python main.py generate

# 3. Train & evaluate models (saves artifacts in models/ and plots in reports/)
python main.py train

# 4. Run interactive prediction in terminal
python main.py predict --interactive

# 5. Launch local interactive web dashboard (http://127.0.0.1:8000)
python main.py serve

# 6. Run unit tests
python -m unittest discover -s tests -v
```

## Batch CSV Prediction

```powershell
python main.py predict --input-csv data/raw/student_data.csv --output-csv reports/batch_predictions.csv
```
