# FashionLens — complete final project

Predict same-season runway attribute shares by fashion house, rank prevalent and emerging attributes, and explore the results in a local FastAPI platform. This is a complete source-code distribution, not a bundle of trained weights or source datasets. Copy your own existing data or let the notebook acquire the public metadata. No fake observations are shipped. Check the source terms and permitted research use first; public accessibility is not an unrestricted license.

## Quick start (macOS, Windows or Linux)
Use Python 3.11 or 3.12 recommended; the existing Mac environment may also work. In the extracted project root:

```bash
python -m pip install -r requirements.txt
python run_project.py --quick
python run_project.py --with-text --original-models
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Use your existing interpreter path on Mac if necessary, replacing `python` in all commands. Quick results are in `results/quick`; select the quick results run in the dashboard to inspect them. Full results default to `results/final`. If you already have `data/raw` and `data/processed`, copy them into this folder before running. Otherwise the runner executes the one data-cleaning notebook and saves an executed copy. You can also run that notebook manually (from the project root or notebooks directory). `--clean` forces regeneration. No raw images are downloaded. The `--original-models` switch also reproduces MLP/LSTM/Transformer and the initial baselines, separately from the stricter final protocol. Their split is not directly interchangeable with the new rolling evaluation. For the earlier TF-IDF experiment use `python fashion_model_training/train.py --with-text --output-dir results/original_text`.

## Full optional visual modality
Confirm permitted use of FashionDB embeddings, verify the raw source revision in `data/raw/manifest.json`, then run:

```bash
python run_project.py --with-text --prepare-visual --original-models
```

This flag confirms that you have checked permissions; it downloads the embeddings, checks exact URL alignment, and fails if mapping cannot be established. Alternatively use `--with-visual` after successfully running `fashion_model_training/visual_features.py --confirm-permitted-use`. MiniLM also requires network access for its first download. The numeric-only path works without these model downloads once cleaned data exists. `--device cpu` is a fallback if MPS fails. Use `--years 2021 2022 2023` to specify backtest targets. `--future-year 2027` requires contiguous eligible histories through 2025; the program will report a skipped fold rather than invent missing data. By default it projects two years after the latest observed year, which is a retrospective projection if the dataset ends in 2023. Check coverage and completeness before interpreting any forecast. The platform flags years at or before the current year.

## Why this is the recommended final approach
Your original validation MAE was 0.043475 for historical mean vs 0.044906 for Transformer. The best observed test MAE (Transformer, 0.041422) was almost identical to historical mean (0.041476). Do not claim the Transformer is superior. The final method uses historical mean as a stable anchor, with residual ridge and a small attention network to learn deviations. The residual head starts at zero, uses MAE loss, early stopping and three seeds; validation can choose a conservative blend with historical mean or the baseline itself. Optional contextual text and FashionCLIP are compared independently and together. Preprocessors fit on training only. Text and visual publication dates are filtered; numerical tag availability is approximated by collection year. Historical data may be incomplete or selected non-randomly.

## Evaluation protocol
For target year t, use historical years t-4 through t-2 (three same-season observations), validation target t-2, training targets through t-4. Validation early stopping and model selection never use target-year labels. The latest observed test and earlier rolling folds are retrospective because earlier project experiments already examined historical results. For independent confirmation obtain a new untouched period. Results are equal-brand, not consumer purchases. Tags overlap, and shares need not sum to one. The optional visual branch is not assumed to improve performance.

## Files and outputs
- `notebooks/Fashion_Trend_Data_Cleaning.ipynb`: download, audit, normalization, tag extraction, merging, temporal splits.
- `fashion_model_training/final_model.py`: final candidate comparison, train/validation/test, selected model, forecast, reproducibility metadata.
- `fashion_model_training/forecast_pipeline.py`, `train_advanced.py`, `train.py`, `models.py`: reusable architecture/training code and prior experiments.
- `fashion_model_training/visual_features.py`: exact-URL visual alignment.
- `app.py`: interactive rankings, model selection, results, learning curves and downloads.
- `results/final/metrics.csv`, `predictions.csv`, `manifest.json`, `fold_*/selection.json`, model checkpoints, training histories, split indices and PCA/ridge artifacts generated by execution.
- `REPORT_GUIDE.md`, `METHODS.md`, `previous_results.csv`: project documentation and user-reported original experiment (not new model output).
- `tests/smoke_test.py`: synthetic-only core training and artifact smoke test; no synthetic data included in real results.

Run `python tests/smoke_test.py` for a small CPU self-check. Optional diffusion concept images: use the legacy moodboard workflow after exporting selected forecasts; see LEGACY_WORKFLOW.md. The final platform already generates a text concept brief, and image generation is not a core forecasting requirement.

## Source links
- https://huggingface.co/datasets/traopia/FashionDB
- https://huggingface.co/datasets/ROSCOSMOS/Vogue-Runway-Weburl-Dataset
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

## Limitations
Real raw data, model checkpoints, new results and the actual browser UI runtime are not bundled or executed here. Run locally to generate them. The source data end year and visual mapping must be checked locally. This package does not establish the winning new model before training and validation.

## FastAPI platform
Open http://127.0.0.1:8000 for the browser dashboard and http://127.0.0.1:8000/docs for Swagger. No Streamlit is required. `/health`, `/models`, `/metrics`, `/forecast/{year}/{season}`, `/predict`, `/training-curve`, and `/download/{name}` expose real exported predictions and metrics. `POST /predict` retrieves and aggregates existing model forecasts; it does not perform live checkpoint inference or extrapolate unsupported years. Example: `{"year":2025,"season":"spring","run":"final"}`. Run `python tests/test_api.py` for an isolated fixture-based API check.
