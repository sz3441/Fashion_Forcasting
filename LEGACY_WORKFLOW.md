# Fashion Trend Forecasting — complete workflow

Use this as a new project root, or copy its files into your existing project_code (preserve your existing data and results). No real datasets, weights or model results are bundled. Original notebook and training scripts are included for reproducibility. Python 3.10–3.12 recommended; use the same working Mac interpreter as before.

## 1. Data and environment
From the project root: `python -m pip install -r fashion_model_training/requirements.txt`. If you already have data/raw and data/processed, copy them here; otherwise open notebooks/Fashion_Trend_Data_Cleaning.ipynb in VS Code and Run All. Check tag coverage, years, permitted uses, and raw manifest. Notebook filters ready-to-wear spring/fall, and calculates shares among tagged images, not sales. Verify completeness of the latest year; excluding incomplete years may change the eligible forecast horizon. Do not assume public access grants training rights.

## 2. Reproduce the original experiments (optional if already complete)
From fashion_model_training: `python train.py --with-text --output-dir results_multimodal`. Then `python train_advanced.py --with-text --output-dir results_exp2_text`. The original test year 2023 has already been examined; do not treat it as a new blind holdout. Residual learning begins at the strong historical mean; MiniLM contextual embeddings use chunking and training-only PCA. The original scripts retain their original split design for comparison.

## 3. FashionCLIP integration (optional, subject to rights)
`python visual_features.py --confirm-permitted-use` only after reviewing permissions. It downloads fashion_clip.npy and image_urls.npy at the raw FashionDB revision, checks array dimensions and uses exact URL matches on sampled runway images; no raw image downloads. A missing revision, object/pickled URL array, mismatched structure or lack of matches stops execution instead of guessing. If upstream uses a different layout, inspect it and obtain a trusted explicit mapping before proceeding. Match counts and revision are recorded. Source: https://huggingface.co/datasets/traopia/FashionDB .

## 4. Rolling-origin evaluation
Quick numeric smoke run: `python forecast_pipeline.py --years 2023 --epochs 2 --seeds 42 --output-dir results_rolling_check`
Full numeric: `python forecast_pipeline.py --output-dir results_rolling_numeric`
Text: `python forecast_pipeline.py --with-text --output-dir results_rolling_text`
All modalities (after step 3): `python forecast_pipeline.py --with-text --with-visual --output-dir results_rolling_all`
Each target year t uses historical same-season observations t-4,t-3,t-2 (default), validation target t-2, training targets <= t-4. This conservative gap is an approximation for image metadata availability: exact image publication dates are not present in the Vogue metadata, so this is not a verified point-in-time archive. Text and visual embeddings require publication dates before January 1 of t-1. PCA fits separately on each fold's training data. Compare matched numeric/text/visual/both models, persistence and historical mean; select each fold's winner using validation MAE only. Seeds 42/43/44 are ensembled. All historical backtests are retrospective/exploratory. No new independent holdout is claimed. Optional lookback experiment: repeat with --lookback 5 on years where enough histories exist; compare common eligible keys, not unmatched populations. Default 2019–2023 folds can be overridden with --years.

## 5. Future forecast
If the latest complete observed year is 2023, target 2025 is the next forecast compatible with the two-year gap: `python forecast_pipeline.py --future-year 2025 --with-text --output-dir results_forecast_2025`. Add --with-visual if aligned visual data exist. A 2025 forecast is retrospective as of December 2026; it is not a live 2027 forecast. To forecast 2027 with the default gap you need complete permitted observations through 2025, including contiguous histories 2023–2025. Update both raw datasets with compatible, licensed, documented sources and rerun the notebook first. Do not fabricate missing years or present old predictions as current. The code refuses missing histories and target years already observed. It does not recursively fill unavailable years. Models are trained in each fold; saved checkpoints and PCA are supplied for reproducibility, not a separate serving API.

## 6. Visualization
`python visualize.py --results results_forecast_2025` creates trend_rankings.csv and prevalence/change PNGs. Rankings aggregate equally across eligible brand-season rows, not image-weighted market share. Changes are relative to the input historical mean, not a year-over-year growth rate. If the historical mean wins, predicted changes are zero; report this honestly. Charts represent the eligible runway panel only.

## 7. Optional generative AI
`python moodboard.py --results results_forecast_2025 --year 2025 --season spring` writes a prompt based on predicted top attributes. For actual generation install `python -m pip install -r requirements_generation.txt` and append `--generate` (requires model download and adequate memory; optional). Generated images are creative illustrations, not observed future trends or validation evidence.

## 8. Report
Use REPORT_GUIDE.md. Report MAE/RMSE/Spearman/Precision@3 and coverage, selected model, fold-level results and limitations. No promise that deep learning beats baselines. Full real-data runs and upstream visual-array layout remain unverified in this environment. Scripts were syntax checked; see final delivery note for additional checks.
