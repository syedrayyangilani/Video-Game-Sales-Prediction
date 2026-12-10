# Model Evaluation Report

## Dataset and split
- Records after duplicate removal and target validation: 16,598
- Training records: 13,278
- Held-out test records: 3,320
- Target: `Global_Sales` (millions of units)
- Features: Platform, Year, Genre, Publisher
- Split: 80% train / 20% test, random_state=42

## Test-set comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 0.4741 | 1.9755 | 0.0711 |
| Extra Trees | 0.4886 | 1.9765 | 0.0702 |
| Ridge Regression | 0.4770 | 1.9874 | 0.0599 |
| Median Baseline | 0.5000 | 2.0888 | -0.0385 |

## Selected model
**Random Forest** was selected for deployment among the feature-based models. Its held-out test MAE is 0.4741 million units, RMSE is 1.9755 million units, and R² is 0.0711.

## Interpretation
The R² score is low (approximately 0.071), so metadata-only features explain only a limited portion of the variation in game sales. This is an honest result rather than a reason to overstate model quality. Sales are highly skewed, and the dataset does not include marketing, review scores, franchise popularity, pricing, or competitive release information. The model is suitable as an academic demonstration of an end-to-end prediction pipeline, not as a dependable commercial forecasting system.

The test metrics were calculated on a random holdout from the historical dataset. They do not establish performance on future game releases.
