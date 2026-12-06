# TabSil 1.5: a technical report, and a component-by-component comparison with other tabular foundation models

**Status:** in progress (2026-12-06). Sections 1 to 10 are being written; section 8.3.7 (the diagnostic reads) was written before its runs, as the record of what each run is expected to show and what each outcome decides.

<!-- sections 1 to 8.3.6 and 8.4 to 10 follow in later commits -->

### 8.3.7 Diagnostic reads (written before they ran, 2026-12-06)

These reads are proposed here. This session writes their code and job specs and reads their results; it submits no job. The supervising session, which reports holding the user's approval of GPU time for them (up to 8 H100-h), submits each job. All are inference: no weight is trained.

**Common setting.** BeyondArena core2k, five of the nine large regression datasets (**D5**): `rossmann_store_sales` (3 splits), `electric_motor_temperature_prediction`, `climate_model_weather_forecasting_1m`, `mercari_price_suggestion_1m` and `allstate_claims_severity` (1 split each); 7 splits. One H100 per job (`training/scripts/report_checks/eval_report.yaml`), seed 0, one random context per fit shared by the 8 members (`--subsample-train-rows`), the 1.5 weights unless stated. With the same seed an arm draws the same context rows and the same member seeds as its reference, so the two differ only in what the arm changes. The four large regression datasets left out are `maps_router_eta_1m` (2,738 s at 200,000 rows on one H100 by unit A's cost model, more than the five together), `cooking_time_1m` and `delivery_eta_1m` (0.970 and 0.981 between 50,000 and 200,000 rows) and `sf_permit_time` (at most 99,847 training rows, so a 200,000-row cap leaves its contexts whole).

**References** (paired by split; the unit is G, the geometric mean over the five datasets of the split-mean RMSE ratio, arm over reference):

| Reference | Run | D5 against the 200,000-row control |
|---|---|---|
| 200,000 rows (the 2026-12-04 control) | MLflow `<run_id>` | 1 |
| 50,000 rows | unit A, MLflow `<run_id>` (with `maps_router_eta_1m` elsewhere) | **0.913**: rossmann 0.784, electric_motor 0.895, climate 0.960, mercari 0.960, allstate 0.982 |
| 10,000 rows | unit A, MLflow `<run_id>` | 0.918: 0.855, 0.767, 1.000, 0.994, 0.998 |
| 50,000 rows, seed 1 against seed 0 | unit A, MLflow `<run_id>` | 1.008 (rossmann 1.050, the others within 0.5%) |

So on D5 the 200,000-row context is 9.5% worse than the 50,000-row one (1 / 0.913). **The recovery** of an arm read at 200,000 rows is $\rho = \ln G_{\mathrm{arm}} / \ln 0.913$: 1 means the arm at 200,000 rows is as good as 50,000 rows, 0 that it changes nothing, below 0 that it is worse.

**Resolution.** Same-seed pairs have no seed noise, but any change of the computation moves every dataset a little: the stage-3 weights against 1.5 at 50,000 rows moved the nine regression datasets by 0.996 to 1.002 except `electric_motor_temperature_prediction` (1.041) (`weakness-research-1-5.md` §3.3), and a reseed moved D5 by 0.8% (rossmann 5%). A change is read as an effect when G moves by more than 1% (that is $|\rho| > 0.11$), and a single dataset when it moves by more than 3% (5% for rossmann). The effect to explain is 9.5%, about ten times that.

**The hypotheses** (section 8.3.6 derives R1 and its toy model):

- **R1, the temperature beyond its trained range.** The logits of a log-scaled attention grow with $a_h \log n$; the trained range ends at $n = 8{,}293$ train rows ($\log n = 9.02$), and 200,000 rows put the temperature at 1.35 times that. The network downstream of the attention was never trained on that sharpness.
- **R2, precision.** bf16 rounding in the attention over 200,000 keys (the kernels' inputs and the stored keys and values are bf16).
- **R3, the code path.** At 200,000 rows the wider tables keep the cell state on the CPU (`_rows_interleaved_offload`, column summaries accumulated over chunks) and the larger attentions may run on cuDNN's kernel (`cudnn_attention_pairs`), where unit A's 50,000-row arms kept the state on the GPU. The paths are tested equal to float32 rounding on small models (`tests/test_interleaved_host_state.py`), not on these tables.
- **R4, one temperature for two tasks.** The row ICL's $a_h$ is shared by classification and regression; regression might want a softer temperature at every length, not only beyond the trained one.
- **R5, distribution shift.** On temporal and grouped splits the test rows differ from the training rows; a sharper attention fits the training rows' local structure more closely. It predicts the loss on temporal and grouped splits only. Against it already: the two random-split tables of D5 also prefer 50,000 rows (mercari 0.960, allstate 0.982).

**Arms and what each hypothesis predicts** (read at the context size in the second column; "recovers" means $\rho$ clearly above 0, "worse" a G clearly above 1 against the arm's reference):

| Arm | Context | Reference | R1 | R2 | R3 | R4 | R5 | Cost (H100-h, estimated) |
|---|---|---|---|---|---|---|---|---|
| (c) stage-3 end weights (`runs:/<run_id>`, trained to 48,000 train rows) | 200,000 | control | recovers: 200,000 rows are 1.13 times its trained $\log n$, not 1.35 | no change | no change | no change | no change | 0.7 |
| (a3) $\log n$ capped at $\log 8{,}293$ in the row ICL and the column summaries | 200,000 | control | recovers | no change | no change | recovers | recovers on temporal and grouped tables only | 0.7 |
| (a1) the cap in the row ICL only | 200,000 | control | the part of (a3) due to the row ICL | no change | no change | as (a3) | as (a3) | 0.7 |
| (a2) the cap in the column summaries only | 200,000 | control | the rest of (a3) | no change | no change | small | as (a3) | 0.7 |
| (b) the 200,000-row temperature on 50,000 rows: $\log n$ set to $\log 200{,}000$ (identical to repeating each context row 4 times, section 8.3.6) | 50,000 | 50,000 rows | worse, toward the control | no change (50,000 keys) | no change (50,000-row path) | worse | worse on temporal and grouped tables | 0.3 |
| R3 check: the state on the GPU (up to 48 GB) and no cuDNN attention | 200,000 | control | equal to rounding | equal | **differs** | equal | equal | 0.7 |
| R2 check: the whole forward in float32 (no autocast), rossmann only | 200,000 | control | equal to rounding | **recovers** | equal | equal | equal | about 0.8 (the float32 slowdown is not measured) |
| R4 check: $a_h$ times 0.8 and times 1.25 in the row ICL and the column summaries (two jobs) | 10,000 | 10,000 rows | no gain at either (10,000 rows are within 1.02 times the trained $\log n$) | no change | no change | 0.8 better | no gain | 0.5 for both |
| $n_{\mathrm{eff}}$ probe: per row-ICL layer and head, the effective number of keys of 64 test rows, at 10,000, 50,000 and 200,000 rows (three jobs, rossmann and climate) | as stated | itself | the toy model of 8.3.6: $n_{\mathrm{eff}} / n$ falls with $n$ | — | — | — | — | 0.8 for the three |

**Decisions, by outcome:**

- **(c)** $\rho \ge 0.3$ with G below 0.99: a longer training length moves the 200,000-row loss, and a long-context stage gets a cost estimate in section 9. G within 1% of 1: stage 3 as trained (2,000 steps) gives no support at 200,000 rows either, and section 9 ranks the temperature rows above a longer stage.
- **(a1) to (a3)** $\rho_{a3} \ge 0.3$: the extrapolated temperature is a cause, and the split between (a1) and (a2) says where; section 9's first training row is a length parametrization of that attention. $\rho_{a3}$ within ±0.11: R1 is not the cause as stated, and the toy model's reading of the 50,000-row optimum is dropped.
- **(b)** worse than 50,000 rows by more than 1%: the temperature alone, with the information of 50,000 rows, reproduces part of the loss ($\ln G_b / \ln (1/0.913)$ is that part). Within 1%: the loss needs the extra keys (R2, R3 or the information of the extra rows), not the temperature.
- **R3 check** any dataset beyond 1%: the large-table path changes values and is investigated before any other reading of the 200,000-row results; within 1%: R3 is closed for these tables.
- **R2 check** rossmann below 0.97 against the control: precision is a cause, and float32 attention for long contexts enters section 9; within 1%: R2 is closed.
- **R4 check** 0.8 better than 1 by more than 1% at 10,000 rows: regression wants a softer temperature within the trained length, a task-specific temperature enters section 9 (it is a parameter of the shared trunk, so it is a fine-tuning row); otherwise R4 is closed.
- **$n_{\mathrm{eff}}$ probe:** descriptive. It decides between the toy model's two regimes (8.3.6): if $n_{\mathrm{eff}}$ grows in proportion to $n$ in every layer, the sharpening R1 rests on is absent, whatever (a) shows.

**Budget:** about 6 H100-h estimated for all arms (cap 8). The supervising session submits (c) first; after it, the spend is re-estimated from its measured time and sent to the supervising session, and the rest goes ahead only within the cap.
