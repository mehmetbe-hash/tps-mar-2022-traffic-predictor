# Tabular Playground Series - Mar 2022 (Traffic Congestion Prediction)

End-to-end tabular regression workflow for the Kaggle **Tabular Playground Series - Mar 2022** competition, following a clean, catalog-aligned methodology (default model configurations, `pd.get_dummies`, and `.dt` datetime extractions without lag/shift engineering or hyperparameter tuning).

## Conclusion

Following the catalog methodology—default model configurations, `pd.get_dummies` encoding, and `.dt` datetime extractions without lag/shift engineering or hyperparameter tuning—the **Tabular Playground Series - Mar 2022** traffic congestion workflow was completed end-to-end. On the 18-feature validation split, `RandomForestRegressor` achieved the lowest error (**MAE: 6.2449**, **R²: 0.7028**, **RMSE: 9.1471**), outperforming `CatBoostRegressor` (**MAE: 6.5385**), `XGBRegressor` (**MAE: 6.6174**), `ExtraTreesRegressor` (**MAE: 6.6375**), `GradientBoostingRegressor` (**MAE: 9.6249**), and `LinearRegression` (**MAE: 12.0994**). After adding `minute` (19 features), `RandomForestRegressor` hit a `MemoryError` even after `astype('int8')` downcasting, so `CatBoostRegressor` (**MAE: 6.5286**, **R²: 0.7016**, **RMSE: 9.1659**) was selected for reliable final execution, persisted as `catboost_congestion.pkl`, and used to generate `submission.csv` (`(2340, 2)`, `0` missing values) while preserving the `RandomForest` result in the comparison record.

## Model Comparison

| Model | Features | R² | RMSE | MAE | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `RandomForestRegressor` | 18 | 0.7028 | 9.1471 | 6.2449 | Best validation MAE (`MemoryError` after adding `minute`) |
| `CatBoostRegressor` | 19 | 0.7016 | 9.1659 | 6.5286 | Final saved model (`catboost_congestion.pkl`) & `submission.csv` |
| `CatBoostRegressor` | 18 | 0.7010 | 9.1749 | 6.5385 | Earlier baseline comparison |
| `XGBRegressor` | 18 | 0.6967 | 9.2408 | 6.6174 | Default configuration comparison |
| `ExtraTreesRegressor` | 18 | 0.6501 | 9.9244 | 6.6375 | Default configuration comparison |
| `GradientBoostingRegressor` | 18 | 0.4533 | 12.4052 | 9.6249 | Default configuration comparison |
| `LinearRegression` | 18 | 0.1975 | 15.0301 | 12.0994 | Linear baseline |
| `RandomForestRegressor` | 19 | — | — | — | `MemoryError` |

## Artifacts

* `catboost_congestion.pkl`: Persisted `CatBoostRegressor` model (19 features).
* `submission.csv`: Competition submission file (`(2340, 2)`, columns: `row_id`, `congestion`, `0` missing values).
* `app.py`: Streamlit application for interactive congestion prediction using `catboost_congestion.pkl`.

## Run Locally (Streamlit)

```bash
pip install -r requirements.txt
streamlit run app.py

## Links

* **Streamlit App:** https://tps-mar-2022-traffic-predictor.streamlit.app/
* **Hugging Face Space:** https://huggingface.co/spaces/Memolarousse/tps-mar-2022-traffic-predictor
* **GitHub Repository:** https://github.com/mehmetbe-hash/tps-mar-2022-traffic-predictor
* **Kaggle Submissions:** https://www.kaggle.com/competitions/tabular-playground-series-mar-2022/submissions

