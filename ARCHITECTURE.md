# System architecture

```mermaid
flowchart TD
 A[Dataset.csv] --> B[Row cleaning and cuisine count]
 B --> C[Random split seed 42]
 C --> D[Training 60%]
 C --> E[Calibration 20%]
 C --> F[Test 20%]
 D --> G[Five-fold CV and fitted pipelines]
 G --> H[Select by CV MAE]
 G --> I[Calibration residuals]
 E --> I
 G --> J[Independent evaluation]
 I --> J
 F --> J
 H --> K[Version 8 artifact]
 I --> K
 J --> K
 K --> L[Streamlit validation and prediction]
 L --> M[Session state and interval display]
 G --> N[Notebook SHAP]
```

## Pipeline
`CityLocation` replaces coordinates with fitted city medians, falling back to country and global medians. `CountryCostNormalizer` divides positive local cost by the fitted country median; it is not exchange-rate conversion. `RestaurantFeatureEngineer` adds log1p votes and relative cost. The column transformer median-imputes numeric values, mode-imputes and one-hot encodes categories, and multi-label encodes cuisines. Unknown categories are ignored by the encoders. All fitted transforms are inside the pipeline and learned from training data.

## Training and evaluation
Random seed 42; five shuffled folds on training only. Select lowest mean clipped MAE. Fit each deployed model on training only, calibrate absolute clipped prediction residuals on calibration only and report test metrics without selecting on test results. Country weighting and feature comparisons are separate experiments; weighting is not automatically adopted. SHAP explains raw estimator output before clipping.

## Runtime
App checks dataset/source SHA-256 and artifact version, caches loading using fingerprints, validates inputs, predicts and clips to [0,5], computes model-specific intervals and saves the successful result, original inputs, warnings and timestamp. Changed inputs trigger a warning; changed artifact invalidates saved results. Session state is not durable storage. Logging uses rotating app.log with terminal fallback.

## Boundaries
No external API, database, authentication or production monitoring is implemented. Dataset and artifact are local files. Do not deserialize untrusted artifacts.
