# Deploying the dashboard to Streamlit Community Cloud

The dashboard is **self-contained**: it ships small committed assets in
`dashboard/assets/` (aggregated summaries + a compact semantic-search index) so
every tab works on a hosted deployment even though the raw dataset and full model
artifacts are gitignored.

## Steps
1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io> → **New app** → pick this repo/branch.
3. Set **Main file path** to `dashboard/app.py`.
4. Under **Advanced settings → Python dependencies file**, point to
   `dashboard/requirements.txt` (the slim, dashboard-only set — avoids installing
   torch-heavy training deps you don't need and keeps the build within memory).
5. Deploy. First load downloads the multilingual embedding model (~120 MB, cached
   afterwards), so the GenAI tab's first search takes a few extra seconds.

## What renders where
| Tab | Hosted (committed assets) | Local after `run_pipeline.py` |
|-----|---------------------------|-------------------------------|
| Executive KPIs | KPI cards + monthly GMV + top categories (from CSV summaries) | same, from live parquet |
| Segments | segment revenue/size (from CSV summary) | same, from live parquet |
| Satisfaction Risk | metrics + SHAP image + causal read (committed JSON/PNG) | same |
| Reviews (GenAI) | live semantic search over the 2.5k-review demo index | 20k-review full index |

## Regenerating the committed assets
After changing the data or pipeline, refresh the committed assets locally and commit:
```bash
python scripts/run_pipeline.py
python scripts/build_dashboard_assets.py
```

> The compact demo index contains a small sample of Olist review text
> (© Olist, CC BY-NC-SA 4.0) purely to power the live search demo.
