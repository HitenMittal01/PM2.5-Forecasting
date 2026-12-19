# Next-Day PM2.5 Forecasting and Mapping

**CS771 – Introduction to Machine Learning | Odd Semester 2026-27 | IIT Kanpur**

## Overview

This project focuses on forecasting next-day PM2.5 (fine particulate matter) concentrations across 468 monitoring stations in Bihar using historical air-quality data.

The objective is to develop a reliable machine learning pipeline for 24-hour-ahead PM2.5 prediction, compare different forecasting approaches, and generate spatial pollution maps to analyse the predicted distribution of air pollution across the state.

The project was completed as part of Mini-Project 1 of CS771 at the Indian Institute of Technology Kanpur.


## Repository Structure

- `mini-project-1.pdf` - Project task
- `Part0_KanpurCleaning.ipynb` – Kanpur sensor data cleaning and analysis.
- `CS771_project_part1_to_part5.ipynb` – Forecasting experiments, feature engineering, model evaluation and spatial mapping.
- `forecast.py` – Final forecasting implementation.
- `model.pkl` – Exported trained model.
- `Report_Project1_771.pdf` – Detailed project report.
- `bihar_stations.csv` – Bihar monitoring station coordinates.
- `kanpur_hourly_clean.csv` – Cleaned Kanpur sensor dataset.

## Project Components

### Part 0: Kanpur Sensor Data Cleaning and Analysis

Analysed raw air-quality sensor data from 76 monitoring stations in Kanpur.

Key tasks:
- Identification of sensor error codes and abnormal readings.
- Detection of spikes, implausible zeroes and stuck sensor values.
- Identification of dropped sensors and network outages.
- Analysis of sensor reliability and data availability.
- Investigation of calibration differences between sensor types.
- Generation of a cleaned hourly dataset.

### Parts 1–2: PM2.5 Forecasting

Developed and evaluated multiple forecasting approaches.

**Baseline models:**
- Persistence baseline.
- Ridge Regression using the prescribed features.

**Feature engineering:**

Explored five groups of features:
- Recent hourly readings.
- Previous days' readings.
- Neighbouring station statistics.
- Network-wide pollution statistics.
- Seasonal features.

Performed feature-group ablation and hyperparameter tuning to identify an effective feature configuration.

Also experimented with Random Forest and HistGradientBoosting models.

**Final model:** Regularized Ridge Regression with 30 features and α = 100.

### Part 3: Forecast Lead-Time Analysis

Compared forecasting performance at different lead times, including 1-hour and 24-hour forecasts, to understand how prediction accuracy changes with the forecasting horizon.

### Part 4: Spatial Forecast Mapping

Generated spatial PM2.5 maps over Bihar using Inverse Distance Weighting (IDW) interpolation.

Compared observed, predicted and persistence-based maps and evaluated spatial prediction performance.

### Part 5: Final Forecasting Pipeline

Implemented and exported the final trained model and forecasting function for next-day PM2.5 prediction.

## Results

Final model performance on the validation period (September–November 2024):

| Metric | Persistence | Ridge Baseline | Final Ridge Model |
|---|---:|---:|---:|
| RMSE (µg/m³) | 32.75 | 29.58 | **29.09** |
| MAE (µg/m³) | 17.47 | 18.16 | **16.60** |

The final model outperformed both baselines on overall RMSE and MAE.

**Spatial evaluation:**

| Metric | Persistence | Final Model |
|---|---:|---:|
| Station RMSE | 28.57 | **25.31** |
| Map RMSE | 15.37 | **14.44** |
| Pattern Correlation | 0.580 | **0.597** |


## Team

- Aryaman Das
- Hiten Mittal
- Kanishk Parmar
- Shivansh Goyal
- Shlok Shrivastav
- Tanish Gupta

**Department of Computer Science and Engineering**  
Indian Institute of Technology Kanpur

## Acknowledgements

Completed as part of CS771 – Introduction to Machine Learning, Autumn 2026, at IIT Kanpur.
