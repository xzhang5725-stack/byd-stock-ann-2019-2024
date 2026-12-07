# BYD Stock Analysis (2019-2024)

Based on Artificial Neural Network (ANN) for stock return prediction.

## Files

- `byd（2019-2024）.docx` - Research report (personal info removed)
- `byd（2019-2024）.csv` - Stock price data (2019-2024), 1449 records, UTF-8
- `byd（2019-2024）.py` - ANN prediction code extracted from Jupyter Notebook

## Usage

```bash
pip install numpy pandas scikit-learn matplotlib
python byd（2019-2024）.py
```

The script reads the CSV file, computes multi-window returns and EMA features,
splits train/test sets, trains an MLPRegressor, and plots predictions.
