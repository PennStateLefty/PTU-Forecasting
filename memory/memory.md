# Implementation Memory

## Date: October 1, 2025

### Project Setup Decisions

1. **Python Version**: Using Python 3.13.7 (available on system) instead of 3.12.x as specified
   - Reason: Python 3.12 not available on system, 3.13 is compatible and has all required features
   - All packages installed successfully

2. **Virtual Environment**: Created venv in project root
   - Location: `/Users/jeremiahgutherie/Development/Tools/PTU-Forecasting/venv`
   - Activated via: `source venv/bin/activate`

3. **Dependencies Installed**:
   - pandas 2.3.3 - Data manipulation
   - numpy 2.3.3 - Numerical computing
   - matplotlib 3.10.6 - Plotting
   - seaborn 0.13.2 - Statistical visualizations
   - scipy 1.16.2 - Scientific computing (includes negative binomial distribution)
   - openpyxl 3.1.5 - Excel file reading
   - pyyaml 6.0.3 - Configuration file parsing
   - plotly 6.3.0 - Interactive visualizations
   - jupyter, notebook, ipykernel - Notebook support
   - statsmodels 0.14.5 - Time series analysis (STL decomposition)
   - prophet 1.1.7 - Forecasting with seasonality

### Data Structure Analysis

**File**: `data/throughput_1week_september.xlsx`

**Structure**: 
- 193 rows × 16 columns
- First 2 rows are headers/metadata
- Row 3 contains actual column headers
- Data starts from row 4

**Observed Columns** (based on inspection):
- Column 0: Hour (UTC) - timestamp like "Sep 25, 2025 3pm"
- Column 1: mode - appears to be "smart" (likely the operational mode)
- Column 2: Avg RPM - Average requests per minute
- Column 3: Appears to have additional metrics
- Columns 4-5: Avg ITPM/OTPM (top hours)
- Column 6: Number of MAU in September so far
- Columns 7-8: ITPM/OTPM per MAU
- Columns 10-13: True Avg/Max ITPM and OTPM

**Data Cleaning Required**:
- Need to skip first 2 rows when loading
- Column 3 (row index 2) contains the actual headers
- Need to parse timestamps from "Sep DD, YYYY HHam/pm" format
- Some columns have "Unnamed" headers that need mapping

**Expected Fields per Design Spec**:
According to the design specification, each hourly record should contain:
- Hour (UTC)
- Avg RPM and Max RPM
- Avg ITPM and Max ITPM
- Avg OTPM and Max OTPM
- Num Req (total requests in hour)
- Avg UPM and Max UPM (users per minute)
- MAU (monthly active users)

**Mapping Strategy**:
Will need to map the actual Excel columns to the expected fields in the data preparation phase of Plan A notebook.

### Notebook Structure Decisions

**Plan A Notebook** (`src/plan_a_gpt4o_forecasting.ipynb`):
- Section 1: Data Loading and Preparation
- Section 2: Data Validation and Sanity Checks
- Section 3: Seasonality and Trend Decomposition
- Section 4: Heavy-Tailed Usage Modeling (3-cohort mixture with negative binomial)
- Section 5: MAU to DAU Conversion
- Section 6: Cost Model and Monte Carlo Simulation
- Section 7: Visualization and Sensitivity Analysis

**Plan B Notebook** (`src/plan_b_agentic_forecasting.ipynb`):
- Section 1: Load Plan A Results and Config
- Section 2: Agentic Architecture Parameters
- Section 3: Per-Request Chain Cost Model
- Section 4: Monte Carlo Simulation for Agentic System
- Section 5: Routing Scenario Comparison
- Section 6: Cost Breakdown and Recommendations

### Configuration File Design

**`config.yaml`** will contain:
- GPT-4o pricing (input/output tokens per 1k)
- Reasoning model pricing
- Completion model pricing
- RAG costs per request
- Cache hit rates and cached token counts
- Agentic probabilities (p_reasoning, p_completion, p_tool_use, p_escalate)
- Step count distributions (Poisson parameters)
- Cohort parameters (shares, request rates)
- MAU to DAU stickiness factor

### Implementation Approach

1. **Modular Design**: Each major analysis component is in its own notebook section with clear markdown documentation
2. **Reproducibility**: Use random seeds for Monte Carlo simulations
3. **Parameter Flexibility**: All assumptions externalized to config.yaml
4. **Progressive Complexity**: Plan A builds foundation, Plan B extends it
5. **Visualization Focus**: Interactive Plotly charts for stakeholder exploration

### Next Steps

- Create Plan A notebook with all sections
- Create Plan B notebook building on Plan A
- Test notebooks with sample data

### Notebook Implementation Decisions (October 1, 2025)

- Built `src/plan_a_gpt4o_forecasting.ipynb` covering both Plan A and Plan B per outline; sections include configuration, validation, seasonality, cohort fitting, Monte Carlo simulations, agentic scenarios, and persistence.
- Data ingestion skips the first two metadata rows, forward fills the header row from row index 2, normalises timestamps to UTC, and coerces numeric columns; derived per-request token metrics and spike ratios feed downstream checks.
- Calibrated cohort means via Nelder–Mead optimisation so the three-cohort negative-binomial mixture matches observed `Num Req` mean and variance; scaled log-normal token parameters to align with empirical means/variances.
- Forecast horizon set to 30 days with linear MAU growth from `config.yaml`; Plan A retains 2,000 trials while Plan B caps at the lesser of 300 trials or configured trials to keep runtimes tractable.
- Agentic simulation includes reasoning/completion/tool/escalation costs with per-scenario overrides (cost-saver, quality-max, adaptive) and writes percentiles plus component breakdowns to `/artifacts` and `/reports/plan_*`.
- Persisted outputs: cleaned hourly dataset, seasonality baseline, cohort parameters, Plan A/Plan B hourly simulations, and percentile summaries. Plotly exports saved into `reports/plan_a` and `reports/plan_b`.

### Outstanding Items

- Execute notebooks end-to-end (current repo holds authored code but cells not yet run in this session).
- Create a dedicated `src/plan_b_agentic_forecasting.ipynb` shell if stakeholders prefer separate notebooks, leveraging the shared artefacts saved above.
