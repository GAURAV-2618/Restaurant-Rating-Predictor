# Dataset Documentation

## Dataset Overview

The Restaurant Rating Predictor uses a historical restaurant dataset containing geographical information, restaurant characteristics, cuisines, pricing, customer engagement, and aggregate ratings.

## Dataset Availability

| Property | Details |
|---|---|
| File Name | Dataset.csv |
| File Format | CSV |
| Location | Project root directory |
| Availability | Included in the GitHub repository |
| Purpose | Machine learning, evaluation, and exploratory analysis |

## Dataset Characteristics

| Attribute | Value |
|---|---:|
| Total Records | 9,551 |
| Total Columns | 21 |
| Countries | 15 |
| Rated Restaurants | 7,403 |
| Unrated Restaurants | 2,148 |
| Training Records | 4,441 |
| Calibration Records | 1,481 |
| Testing Records | 1,481 |

## Data Processing

The dataset is processed using the project's existing preprocessing and feature engineering pipeline.

Major processing operations include:

- Input data validation.
- Exclusion of unrated restaurants from model training.
- Country-specific cost normalization.
- Multi-label cuisine encoding.
- Geographical feature engineering.
- Logarithmic feature transformation.
- Independent training, calibration, and testing splits.

## Dataset Integrity

The application uses SHA-256 fingerprint validation to ensure compatibility between the dataset, relevant source code, and trained model artifact.

Modifying the dataset may require regeneration of the model artifact. The original dataset should be preserved unless an intentional dataset update is required.

## Dataset Limitations

- The dataset contains historical rather than real-time information.
- Restaurant distribution varies across countries.
- Geographical representation is imbalanced.
- Unrated restaurants are excluded from model training.
- Predictions depend on the quality and availability of restaurant attributes.
- The dataset does not establish causal relationships between restaurant characteristics and ratings.

## Dataset Source and Usage

Original source: [Insert verified original dataset URL]

License: [Insert verified dataset license]

The dataset is used for educational, analytical, and machine learning purposes. Redistribution and usage must comply with the original dataset's applicable terms.