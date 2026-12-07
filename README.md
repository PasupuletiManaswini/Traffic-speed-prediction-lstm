# Traffic Speed Prediction Using LSTM and RITIS Data

An IoT and deep learning project that forecasts highway traffic speed from roadside sensor data using an **LSTM (Long Short-Term Memory)** neural network.

The data comes from the **Regional Integrated Transportation Information System (RITIS)**, a platform that transportation agencies use for mobility analytics. It records 5-minute traffic readings on **I-95 Northbound** (31 October 2025). The notebook takes the raw sensor data through cleaning, exploration, sequence generation, model training and evaluation.

![Actual vs predicted speed](images/actual_vs_predicted.png)

## Dataset

| Column | Description |
|---|---|
| `measurement_tstamp` | Timestamp (5-minute intervals) |
| `tmc_code` | Road segment / sensor ID |
| `speed` | Measured speed (mph), the **forecast target** |
| `reference_speed` | Typical free-flow speed |
| `travel_time_minutes` | Travel time across the segment |
| `confidence` | Data confidence score |

93,024 raw rows (67,488 after cleaning). The dataset was provided for the course and isn't included in this repo. Place a RITIS CSV with these columns in `data/`.

## Method

1. **Load & inspect:** parse timestamps, sort chronologically, set a time index.
2. **Clean:** forward-fill missing values, drop duplicates, remove non-positive speeds.
3. **Explore:** plot speed over time, its distribution and a zoomed 24-hour window.
4. **Prepare sequences:** scale with MinMaxScaler, then use a sliding window (previous 20 readings → next speed). Split 70/15/15 into train/validation/test **without shuffling** to preserve time order.
5. **Model:** LSTM (64 units) → Dropout (0.2) → Dense(1). Uses the Adam optimiser and MSE loss, with early stopping (patience 5, best weights restored).
6. **Evaluate:** RMSE, MAE and MAPE on the test set, plus actual-vs-predicted and residual plots.

## Results

| Metric | Test set |
|---|---|
| RMSE | 9.20 mph |
| MAE | 7.47 mph |
| MAPE | 12.5 % |

| Training loss | Speed distribution |
|---|---|
| ![Training loss](images/training_loss.png) | ![Distribution](images/speed_distribution.png) |

## Limitations and next steps

The file holds readings from many road segments (`tmc_code`) at each timestamp. Sorting only by time interleaves these sensors, so each 20-step window mixes readings from different segments. The model therefore mostly learns the overall average speed (see the smooth predicted line above), not each road's own pattern. Planned improvements:

- Build sliding windows **per sensor** (group by `tmc_code`), or forecast one segment at a time.
- Add features such as `reference_speed`, time of day and day of week (multivariate LSTM).
- Use more days of data, and compare against baselines (persistence, ARIMA) and against GRU / CNN-LSTM models.

## Tech stack

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · Matplotlib · Google Colab

## How to run

**Google Colab:** open `traffic_speed_prediction_lstm.ipynb` in Colab and run all cells. It asks you to upload the CSV.

**Locally:**
```bash
pip install -r requirements.txt
# put the RITIS CSV in data/
jupyter notebook traffic_speed_prediction_lstm.ipynb
```

## Project structure

```
traffic_speed_prediction_lstm.ipynb   Full notebook with outputs and discussion
data/                                 Put the RITIS CSV here (not tracked)
images/                               Figures used in this README
requirements.txt
```

*Course project for CNT 6167 Internet of Things.*
