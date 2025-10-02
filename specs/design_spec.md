# Design Specification: Forecasting Traffic and Cost for an RAG‑based GPT‑4o Application and an Agentic Architecture

1. Purpose

This document specifies the analysis tasks and data‑science workflows required to forecast usage and pricing for a public‑facing application built on OpenAI’s GPT‑4o and to plan for a future agentic architecture that mixes reasoning and completion models. The goal is to provide a repeatable process that accounts for heavy‑tailed user behaviour, seasonality, prompt caching and the costs of both large‑language‑model (LLM) calls and retrieval‑augmented‑generation (RAG) components.

2. Background and Inputs

2.1 Application context
- The application currently implements a RAG pattern over a corpus of research documents. When users submit a question, the system searches for relevant passages and feeds them along with the query into GPT‑4o running on Azure. Responses are returned to the client.
- Metrics are rolled up by hour. Each hourly record includes average and maximum requests per minute (RPM), input tokens per minute (ITPM) and output tokens per minute (OTPM), total requests, average and maximum distinct user IDs per minute (UPM) and a monthly active user (MAU) snapshot.
- In the future the team intends to deploy an agentic orchestration layer that can invoke a reasoning model for planning and a cheaper completion model for generation.

2.2 Data fields

Each hourly record contains the following fields:
- Hour (UTC) – timestamp of the hour.
- Avg RPM and Max RPM – average and maximum number of questions asked per minute during this hour, excluding idle minutes. According to the data dictionary, Avg RPM represents the “Average number of AskGartner questions per minute asking in this hour excluding idle minutes”.
- Avg ITPM and Max ITPM – average and maximum number of input tokens per minute used by the LLM during this hour.
- Avg OTPM and Max OTPM – average and maximum number of output tokens per minute returned by the LLM during this hour.
- Num Req – total number of questions asked in the hour.
- Avg UPM and Max UPM – average and maximum distinct user IDs per minute, excluding idle minutes.
- MAU – monthly active users (snapshot or daily roll‑up).

These columns are assumed to be stored in an accessible data warehouse (e.g., Redshift or BigQuery) and can be loaded into Python or R for analysis.

2.3 Cost drivers

Prices for GPT‑4o and other models are not included in the dataset and should be passed as configuration parameters. Each model typically charges separate rates per 1,000 input tokens and per 1,000 output tokens. RAG‑side costs (vector search queries, semantic re‑ranker calls, embedding updates) and prompt caching effects should also be parameterised. The specification below refers to variables such as `price_per_1k_in_tokens_gpt4o`, `price_per_1k_out_tokens_reasoning`, etc.

3. Plan A – Current GPT‑4o System (Single‑Model)

3.1 Data preparation and validation
1. Data loading – extract hourly metrics and MAU values from the warehouse for the analysis period. Ensure timestamps are in a consistent time zone (UTC) and have no missing hours.
2. Identity checks – validate that `Avg RPM × 60 ≈ Num Req` for each hour (tolerating small aggregation error). If discrepancies exceed 5–10%, flag the hour for investigation.
3. Token‑per‑request sanity – compute mean input tokens per request as `avg_in_tokens_per_req = Avg ITPM / Avg RPM` and mean output tokens per request as `avg_out_tokens_per_req = Avg OTPM / Avg RPM`. Flag any hour where these ratios exceed three times the rolling median. This catches instrumentation errors or unusual prompts.
4. Spike ratios – compute `max_to_avg_rpm = Max RPM / Avg RPM` and `max_to_avg_upm = Max UPM / Avg UPM`. These factors indicate burstiness and will be used to simulate peaks.

3.2 Seasonality and trend decomposition
1. Aggregate to hour‑of‑week – create a column `hour_of_week = day_of_week × 24 + hour_of_day` (0–167). Compute the mean Avg RPM, mean input tokens per request and mean output tokens per request for each hour of the week. This yields a baseline seasonality curve capturing weekday/weekend patterns and business‑hour effects.
2. Trend estimation – compute a rolling or LOESS trend on Avg RPM to detect growth or decline across the period. If enough history is available (e.g., multiple weeks), fit additive models (Prophet or STL) that separate trend and seasonality. The trend informs the base MAU to DAU conversion.

3.3 Heavy‑tailed usage modelling

Public applications often exhibit heavy‑tailed traffic: a small fraction of users generate many requests while most users ask only a few questions. A Poisson assumption (equal mean and variance) is inadequate. The negative binomial distribution (a generalisation of the Poisson) offers greater flexibility; it models overdispersed counts where variance exceeds the mean. It is a natural extension of the Poisson and adapts to situations where we model the number of events until a certain number of successes occur.

To model this heterogeneity without per‑user data, implement a three‑cohort mixture:
- Casual cohort (C) – users who occasionally ask questions. They have a low request rate and short prompts.
- Regular cohort (R) – typical users with moderate request rates and moderate prompt lengths.
- Power cohort (P) – heavy users who drive most load; they may have long prompts and call the system frequently.

Use the hourly aggregates to infer cohort shares and parameters:
1. Estimate active users per minute – `avg_active_users_per_min ≈ Avg RPM / mean_requests_per_user_per_min`. Since per‑user counts are unobserved, iteratively fit parameters for each cohort so that the weighted average of cohort request rates matches Avg RPM and the variance matches the observed spike ratios.
2. Assign token lengths – fit log‑normal distributions to `avg_in_tokens_per_req` and `avg_out_tokens_per_req` across hours. Assume each cohort has its own log‑normal parameters; solve for these by matching the mixture’s overall mean and variance to observed values.

This mixture approach reflects the heavy‑tail property and will be used to simulate request counts in the forecast.

3.4 MAU to DAU conversion and participation curves
1. Stickiness – estimate daily active users (DAU) as a fraction of MAU. Use historical data or industry benchmarks (e.g., 25–45% for public Q&A tools). Expose this parameter for scenario analysis.
2. Participation by cohort – allocate the DAU across the C/R/P cohorts. Casual users might log in only once every few days; power users may appear daily. Encode participation probabilities per cohort.
3. Hourly participation – use the hour‑of‑week baseline to distribute active users across hours. For each hour, sample the number of active users per cohort from a binomial distribution given the cohort’s participation probability.

3.5 Cost model and Monte‑Carlo simulation
1. Per‑request cost – compute the cost of a single request using the pricing parameters and caching rules:

```python
effective_in_tokens = (1 - cache_hit_rate) * tokens_in + cache_hit_rate * max(tokens_in - cached_prefix_tokens, 0)
cost_request = (effective_in_tokens / 1000) * price_per_1k_in_tokens_gpt4o                 + (tokens_out / 1000) * price_per_1k_out_tokens_gpt4o                 + rag_cost_per_request
```

2. Simulation loop – for each future hour in the forecast horizon:
   a. Sample the number of active users per cohort using the participation curves.  
   b. For each active user, sample the number of requests from a negative binomial distribution with the cohort’s mean and dispersion parameters.  
   c. For each request, sample input and output tokens from the cohort’s log‑normal distributions.  
   d. Compute the per‑request cost and sum across all requests to obtain the hourly cost.
3. Repeat – perform 1,000–2,000 Monte‑Carlo trials. Store the distribution of monthly totals, daily peaks and hourly peaks. Compute percentiles (P50, P90, P99) to understand typical and worst‑case costs.
4. Sensitivity analysis – vary assumptions (`stickiness`, cohort shares, token drift, `cache_hit_rate`, pricing) to identify key cost drivers. Present the results in a tornado chart or table.

3.6 Deliverables for Plan A
- Cleaned dataset with derived fields (mean tokens per request, spike ratios, hour‑of‑week index, sanity flags).
- Baseline seasonality curves for RPM and token lengths.
- Estimated cohort parameters (shares, request rates, token length distributions).
- Monte‑Carlo simulation code producing monthly cost distributions, peak hour distributions and sensitivity tables.
- Visualisations: time‑series plots of actual vs. simulated RPM, histograms of tokens per request, and cost vs. MAU curves with confidence bands.

4. Plan B – Agentic Architecture (Mixed Models)

4.1 Additional data requirements

The agentic architecture will orchestrate multiple models and tools. Each request becomes a chain of steps (think → tool → act → revise) with branching probabilities. Instrumentation should capture, or the analyst must assume, at least:
- Reasoning invocation probability (`p_reasoning`) – probability that a request triggers the reasoning model.
- Number of reasoning steps (`n_reasoning_steps`) – distribution (e.g., Poisson) of how many times the reasoning model is called when invoked.
- Completion invocation probability (`p_completion`) – probability of calling the completion model after reasoning.
- Number of completion steps (`n_completion_steps`) – distribution of completion iterations.
- Tool invocation probability (`p_tool_use`) – probability of performing a RAG query or external API call between steps.
- Escalation probability (`p_escalate`) – probability of escalating to a more powerful model (e.g., GPT‑4o) when the initial step fails.
- Token distributions – log‑normal distributions of input and output tokens for reasoning steps and completion steps separately.

If step‑level telemetry is not yet available, start with priors (e.g., 30% of requests require one reasoning call, 10% require two, completion steps tend to be shorter) and refine as data arrive.

4.2 Per‑request cost for agentic chains

Define the per‑request cost as the sum of costs for each step plus RAG/tool costs. For each simulated request:
1. Reasoning steps – with probability `p_reasoning`, sample `k ~ Poisson(n_reasoning_steps)`. For each step i in 1…k:

Python Snippet:
```python
tokens_in_i, tokens_out_i = sample_log_normal_reasoning()
effective_in_i = (1 - cache_hit_rate_reasoning) * tokens_in_i + cache_hit_rate_reasoning * max(tokens_in_i - cached_prefix_tokens_reasoning, 0)
cost_reasoning_i = (effective_in_i / 1000) * price_in_reasoning + (tokens_out_i / 1000) * price_out_reasoning
```

2. Completion steps – with probability `p_completion`, sample `m ~ Poisson(n_completion_steps)`. For each step j:

Python Snippet:
```python
tokens_in_j, tokens_out_j = sample_log_normal_completion()
effective_in_j = (1 - cache_hit_rate_completion) * tokens_in_j + cache_hit_rate_completion * max(tokens_in_j - cached_prefix_tokens_completion, 0)
cost_completion_j = (effective_in_j / 1000) * price_in_completion + (tokens_out_j / 1000) * price_out_completion
```

3. Tool/RAG costs – between steps, with probability `p_tool_use`, add the cost of a RAG query or other tool (e.g., vector search fee, semantic rerank fee). Use empirical averages or vendor pricing.
4. Escalation – with probability `p_escalate`, either replace the final step with a higher‑tier model or add an extra step using the more expensive model’s pricing.

4.3 Simulation process

The outer loop for Plan B is similar to Plan A but the inner per‑request cost includes the chain above:
1. Cohort and participation modelling – reuse the C/R/P mixture and seasonality modelling from Plan A. Determine how many requests occur in each hour.
2. Step‑level chain generation – for each request, draw a random chain of steps based on `p_reasoning`, `n_reasoning_steps`, `p_completion`, etc. Sample token lengths for each step using separate log‑normal distributions for reasoning and completion. Compute step‑level costs and sum them.
3. Monte‑Carlo trials – run many trials to obtain distributions of monthly and peak costs under different routing strategies.
4. Routing scenarios – define distinct policies:
   - Cost‑saver – minimise reasoning calls; limit to one completion step; low tool usage.
   - Quality‑max – allow multiple reasoning steps and re‑queries; high completion probability and tool usage.
   - Adaptive – vary step counts based on request length or user cohort (power users may trigger more reasoning).

4.4 Deliverables for Plan B
- Parameterised configuration for the agentic simulation (probabilities, step counts, token distributions, model prices, cache settings).
- Code to simulate agentic request chains and compute per‑request cost.
- Cost vs. MAU curves for each routing scenario with P50/P90 confidence intervals.
- Breakdown of where money is spent (reasoning vs. completion vs. tools) to guide optimisation.
- Recommendations for default routing thresholds given a target service‑level objective and budget.

5. Implementation Notes
- Modular code – implement the analysis in a modular fashion. Separate data loading, cohort fitting, seasonality estimation, and simulation into distinct functions or notebooks so that each component can be tested independently.
- Configuration file – store pricing, caching and routing parameters in an external JSON or YAML file. This allows finance teams to adjust assumptions without editing code.
- Version control and reproducibility – use Git for code and maintain a `requirements.txt` with package versions. Parameterise random seeds for reproducibility.
- Visualisation – use Matplotlib or Plotly for charts. Provide interactive notebooks or dashboards to help stakeholders explore “what‑if” scenarios.

6. Assumptions and Further Questions
1. Model prices – ensure the finance team supplies up‑to‑date prices for GPT‑4o and any other models. If using Azure OpenAI, check whether input and output tokens are billed differently.
2. Cache behaviour – confirm how prompt caching works in your deployment. Does caching reduce billable tokens? What fraction of prompts are cache hits? How many tokens are saved on a hit?
3. RAG and tool costs – identify per‑query costs for vector search, semantic re‑rankers, embedding refreshes and any external APIs.
4. Telemetry for agentic prototype – instrument the agentic system to record the number of reasoning and completion steps per request, tokens in/out per step and tool invocations. Without this data, Plan B relies on assumptions.
5. Growth scenarios – decide on MAU growth projections (e.g., linear, exponential or logistic). Use business insights or marketing plans to anchor the forecast.

7. Rationale and Critical Thinking
- Why heavy‑tail modelling? – A naive linear scaling from MAU to requests assumes all users behave similarly. In reality, user demand often follows a heavy‑tailed distribution. The negative binomial distribution generalises the Poisson and can accommodate over‑dispersion. Modelling cohorts with different request rates captures the behaviour of power users and prevents underestimating peak loads.
- Why Monte‑Carlo simulation? – Deterministic forecasts based only on average rates ignore variability and risk. Running thousands of simulations produces distributions of costs and peak loads, enabling budgeting at P50, P90 or P99 confidence levels.
- Why agentic chains? – In an agentic architecture, a single user request may involve multiple LLM calls and tool invocations. Modelling the call graph and its probabilities is essential to predict costs accurately. Without it, budgets will underestimate the impact of multi‑step reasoning and escalation.