# Project Explanation

The project cleans the UCI Air Quality dataset, converts -200 sentinel values into missing values, derives a transparent pollution-severity class from the available pollutant measurements, and trains machine-learning classifiers.

The user enters CO, NMHC, benzene, NOx, NO2, temperature, relative humidity and absolute humidity. The selected ML model predicts one of three classes: Healthy, Moderate or Harmful.

This is a project-specific pollution classification, not official AQI. Official AQI would require an AQI-compatible dataset and country-specific pollutant breakpoints.
