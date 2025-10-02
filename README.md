# PTU Forecasting

Forecasting toolkit for a retrieval-augmented GPT-4o application and future agentic orchestration. The project quantifies daily/hourly demand, token usage, and operating costs under multiple routing strategies using Monte Carlo simulation and cohort-based user models.

## Repository Layout

- `config.yaml` – pricing, caching, cohort, and scenario assumptions loaded by the analysis notebooks.
- `requirements.txt` – Python dependencies for notebooks and scripts.
- `examine_data.py` – quick inspection utility for confidential Excel extracts in `data/`.
- `src/plan_a_gpt4o_forecasting.ipynb` – baseline single-model (GPT-4o) forecasting workflow.
- `src/plan_b_agentic_forecasting.ipynb` – agentic multi-model forecasting workflow with routing scenarios.
- `artifacts/` – generated charts, tables, and serialized results (safe to delete/regenerate).
- `data/` – confidential source data; excluded from version control.
- `memory/` and `reports/` – project notes and reporting assets.

## Getting Started

1. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place the latest confidential data extracts (e.g., `throughput_1week_september.xlsx`) inside `data/`. The `.gitignore` already prevents accidental commits.
4. Launch Jupyter to run the notebooks:
   ```bash
   jupyter lab
   ```

## Usage

- **Quick sanity check:** run `examine_data.py` to validate column names, shapes, and token statistics before deeper analysis.
- **Plan A notebook:** cleans and explores historical usage, fits cohort parameters, and runs Monte Carlo simulations for the current GPT-4o deployment.
- **Plan B notebook:** extends the simulation to reasoning/completion chains, evaluates routing policies, and produces cost distributions for alternative architectures.
- Update `config.yaml` to explore new pricing, caching behavior, cohort mixes, or growth scenarios. All notebooks read from this file to keep assumptions centralized.

## Expected Data Shape

The notebooks expect an hourly-granularity dataset with the following columns (Excel or CSV) located in `data/`:
- `hour_utc`: timestamp marking the hour bucket in UTC.
- `avg_rpm`, `max_rpm`: average and peak requests per minute during the hour.
- `avg_itpm`, `max_itpm`: average and peak input tokens per minute.
- `avg_otpm`, `max_otpm`: average and peak output tokens per minute.
- `num_req`: total requests for the hour.
- `avg_upm`, `max_upm`: average and peak distinct users per minute.
- `mau`: monthly active users snapshot aligned with the hour.

Additional columns are ignored if present. Ensure numeric fields are stored as floats/ints and timestamps are parseable by pandas (`pd.to_datetime`). Rename columns to the schema above before running the notebooks to avoid refactoring code cells.

## Data Handling and Security

- The `data/` directory is intentionally excluded from Git. Never commit raw telemetry or customer-identifiable information.
- Treat generated artifacts containing sensitive metrics (inside `artifacts/` or `reports/`) with the same care; purge or redact them before sharing externally.

## Contributing

- Keep notebooks modular and add narrative markdown explaining new analysis steps.
- Document new parameters in `config.yaml` and note upstream data requirements in `memory/memory.md`.
- Before opening a PR, rerun both Plan A and Plan B notebooks or relevant unit tests to ensure reproducibility and consistent outputs.
- Use descriptive branch names (e.g., `feature/agentic-scenario-tuning`) and include sample outputs or screenshots in the PR description when applicable.

## Roadmap Ideas

- Automate nightly ingestion and validation for hourly telemetry.
- Add CLI entry points for running simulations without notebooks.
- Publish templated reports from `reports/plan_a` and `reports/plan_b` using the latest run artifacts.
