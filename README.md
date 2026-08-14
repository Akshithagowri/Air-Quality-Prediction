# AirSense ML — Air Quality Condition Prediction

## Goal
Predict a simplified air-quality condition — **Healthy, Moderate, or Harmful** — from pollutant and environmental measurements in the UCI Air Quality dataset.

## Important note
This dataset does not contain official AQI, PM2.5, or PM10. Therefore this project does **not** claim to calculate government AQI.

The target label is created from the dataset itself:
- each pollutant is converted to its historical percentile rank;
- pollutant percentiles are averaged into a severity score;
- Healthy: score <= 0.40
- Moderate: 0.40 < score <= 0.80
- Harmful: score > 0.80

## Features used
CO(GT), NMHC(GT), C6H6(GT), NOx(GT), NO2(GT), T, RH, AH

## Models
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Best generated model: **Random Forest**

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dashboard
- Dashboard
- Predict Air Quality
- Pollution Analytics
- Model Performance
- Dataset Explorer

## Light Purple UI
The dashboard uses a light purple visual theme and button-style sidebar navigation.
There are no radio-button navigation controls.
