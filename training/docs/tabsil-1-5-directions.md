# After TabSil 1.5: directions for the architecture and for retraining

A companion to the technical report on TabSil 1.5 (`tabsil-technical-report.md`, "the report" below). The report describes the model and analyses its weaknesses. This document turns the analysis into candidates and ranks them. Each candidate gives its mechanism, its evidence by kind (derived, measured by us, read in a paper), what would have to be built, its cost and where the cost comes from, and the cheapest experiment that decides it, with the decision for each outcome. Candidates that train nothing come first in each track. No run proposed here is approved; the costs are for the decision.

The two weaknesses are the unit: **W1**, tables of 100,000 to a million rows (error and time), and **W2**, forecasting.

## 1. What can be expected

### 1.1 W1, error

The yardstick is TabSil's error over TabPFN-3.5's on BeyondArena's 22 datasets with at least 100,000 training rows ($G$ over datasets): 1.077 with the defaults, 1.040 with a context per member, 1.020 with TF-IDF text features as well (report §8.6). The candidates of track A act mostly on the regression part, 9 of the 22.

- Removing the long-context loss is measured two ways, the cap and the stage-3 weights (report §10.7). Neither moves the yardstick by itself: the per-member setting already avoids the loss by reading 50,000 rows.
- What is gained beyond that is what more rows are worth once the loss is gone. Measured at 200,000 rows against a 50,000-row context of the 1.5 weights, with what it implies for the yardstick:

| Candidate | Four ungrouped regression tables | The grouped regression table | Six classification tables | Yardstick, from 1.040 |
|---|---|---|---|---|
| A1, the cap at 50,000 keys | 1.3% better | 1.7% worse | unchanged (the cap is for regression only) | about 1.036 by this estimate; **1.042 measured** as a setting with a context per member |
| A2, the stage-3 weights | 2.3% better | 10% worse | about 1% better | at best about 1.036, or 1.030 with the classification gain (upper estimate; not read with a context per member) |
| A4, a stage of 500 to 1,000 steps | 2.0% better at the trial's step 1,000 | 11% worse at step 1,000 | not measured | A2's if a finished short stage does what the checkpoint did: at best about 1.037, or 1.031 (upper estimate) |
| A1b, the softest setting on large tables declared grouped | unchanged | 9% better (the cap at 8,293 keys) | the two grouped tables 9% and 5% better, the other four unchanged | at best about 1.029, if all three grouped tables are declared (upper estimate) |

- How the last column is made: the ungrouped tables' ratio for 8 of the 9 regression datasets, the grouped table's for the ninth, and for the 13 classification datasets either nothing or the 0.990 measured on six of them, as a geometric mean over the 22. It is an estimate from five regression and six classification tables at one shared context, not a run of the 22 datasets. With TF-IDF features every value is 2% lower.
- The stage-3 gain on classification is given both ways because its experiment missed its rule's threshold by 0.0002 (report, appendix A): by the rule the estimate is 1.036, with the observed gain 1.030.
- **The estimate is an upper one.** The first three columns come from experiments in which the 8 members share one context. A1 was then read as a setting, 200,000 rows per member with the cap against 50,000 rows per member, on all nine regression datasets: 1.004 (interval 0.998 to 1.013), level, at 3.5 times the time. The members of the short setting already read 400,000 distinct rows between them, so the rows a longer context adds were not new to the ensemble. The same may hold for A2 and A4, whose per-member reads do not exist.
- So each candidate moves the yardstick by at most 0.4% to 1.1%, and the one that was measured as a setting by nothing. It does not grow with the context either: from 200,000 rows to all rows the capped model gains about 1% on the two tables read (0.986 and 0.995; report §10.7).
- **The whole gap, for scale.** TabPFN-3.5 is itself weak on large tables, so the yardstick understates what is missing. From the per-dataset errors of the 18 reference methods in the harness's pool (the comparison files that `training/scripts/large_tables/gap_breakdown.py` writes), TabSil's error on the 22 large datasets with the per-member setting (A0), $G$ with its interval:

| Against | All 22 | Regression, 9 | Classification, 13 |
|---|---|---|---|
| The best method on each dataset | 1.111 (1.062 to 1.168) | 1.098 (1.033 to 1.181) | 1.120 (1.054 to 1.201) |
| RealMLP (tuned + ensembled), first by Elo on the large subset | 1.072 (1.016 to 1.131) | 1.088 | 1.062 |
| TabPFN-3.5 (the yardstick) | 1.040 (0.992 to 1.096) | 1.041 | 1.040 |
| Kumo-Tabular | 1.040 (1.005 to 1.087) | 1.054 | 1.031 |

- The best method differs by dataset: RealMLP (tuned + ensembled) on 4 of the 22, Kumo-Tabular, TabPFN-3.5 and LightGBM (tuned + ensembled) on 3 each, six other methods on the rest. TabSil is the best on one. The first row is an envelope over 18 methods chosen on the test error, so it is the upper end of what can be missing; the second row is the gap to the one method that leads the subset. With the defaults instead of A0 the two rows are 1.151 and 1.110.
- **So what is measured closes at most 1 of 7 points.** The gap to the leading method on large tables is 7% and to the envelope 11%. The inference candidates and a short long-context stage are worth 0.4% to 1.1% by upper estimates, and the one that was read as a setting closed nothing. Anything beyond is a retraining whose effect on large tables is not known (A7, A8).
- In BeyondArena's large-subset Elo: not known. The subset moved from 820 to 948 when the error fell by 5.3% (report §8.6), with an interval of about ±90.
- For scale: no published tabular foundation model is strong here. TabPFN-3.5: "Tuned and ensembled MLPs retain the highest performance on grouped, temporal, and large datasets" (arXiv:2609.17895 §2.2). Kumo-Tabular: "On tables with more than 100K training rows, it ranks ninth" (arXiv:2611.23001 §9). The BeyondArena paper finds more than 100,000 training rows one of the two properties that significantly worsen the best foundation model's rank (arXiv:2606.30410 App. D.4).

### 1.2 W1, time

Two things bind, and they are different (report §7).

- Wide tables: the cell state. A3 removes that limit.
- Every table: the row ICL, in which each training row attends to all others in 24 layers: 0.24 ns per pair, so $2.4 \cdot 10^{-10} n (n + m)$ s per member. At a million rows and 250,000 test rows that is 300 s per member, 40 minutes for the 8 members, whatever else is done. Measured: one split of a million rows took 2,537 s for the 8 members.
- "A million rows of context in minutes" is therefore possible today only with one member on a table of up to about 100 columns (about 5 minutes of row ICL and 1 to 2 before it). It is not possible with 8 members, nor on wide tables before A3.
- The levers within the architecture: fewer members (4 members cost 11 Elo and 1 member 81 on TabArena-Lite with the v1 weights, report §8.6), and per-member contexts, which make the cost linear in the rows used.
- Beyond the architecture: a row ICL that is not quadratic. TabPFN-3.5 states its own limit, "All scale quadratically in the number of training rows for datasets larger than 128k rows" (arXiv:2609.17895 §2.6). InducedTFMs report 15.5 times the speed of TabICLv2 at 320,000 rows with induced attention, for classification, and "Regression and longer training stages are untested here" (arXiv:2611.32504 §5, §6). TabPFN-4's pages were not read.

### 1.3 W2

The measured candidates (B0, B3) reach the level of TabPFN-TS on TabPFN v2 on the 10-task suite. On the full board that line stood at 39.6 (TabPFN-TS) and 43.1 (TabPFN-TS-3) SQL skill against 47.3 for Chronos-2 in 2026-05 (arXiv:2605.13986 Table 1). The board has moved since; its current result files were not read. So B0 to B3 aim at a place in the lower half of today's board; anything above is another kind of change (B5).

## 2. Track A: large tables

| Rank | Candidate | Kind | Effect on W1 | Cost |
|---|---|---|---|---|
| A0 | A context per member, regression 50,000 rows and classification 200,000 (PR #72, on `dev`) | inference, done | measured: $G$ 0.966 on the 22 large datasets, the yardstick from 1.077 to 1.040; 6.7 times less time at 50,000 rows for both tasks | none |
| A1 | Cap the key count that the temperatures read, in the row ICL and the column summaries together, for regression | inference: the model's code, no training | measured: the loss is gone at every cap tried and up to a million rows. As a setting with a context per member it is level with A0 (1.004 on the nine regression datasets) at 3.5 times the time. The yardstick does not move | none to train |
| A1b | The softest setting when the caller declares that the test rows of a large table come from other groups | inference option, no training | measured on the three grouped tables among the 22, and found on them after the fact: 0.813, 0.913 and 0.947 against the control with the temperatures held at 8,293 keys. Yardstick: 1.040 to about 1.029 if all three are declared (estimate) | none to train |
| A1c | The group identifier as a categorical feature | inference; the harness must keep the column | not measured for TabSil. TabPFN-3.5 reports 48 to 80 Elo on BeyondArena's grouped data for its own models | none to train; a harness change and one run |
| A2 | The stage-3 end weights as they are | existing weights | measured with a shared context: 2.3% better than a 50,000-row context on the four ungrouped tables (1.0% better than A1 there); 10% worse on the grouped one; about 1% better on six classification tables; level on TabArena. Yardstick: at best 1.040 to about 1.036, or 1.030 with the classification gain (estimate); not read with a context per member | none to train; one read of 1.5 H100-h |
| A3 | The context of wide tables without the host state (recompute; or summaries from a subset) | inference code | time and memory: 500 s to 204 s per member at 200,000 × 771 on an 8-GPU node; a million rows of a wide table become possible. The yardstick does not move | none to train; about 2 H100-h of profiling |
| A4 | A long-context stage, as short as suffices | additional stage | A2's, if a finished short stage does what the trial's step 1,000 did: at best about 1.037, or 1.031 (estimate) | 137 H100-h per 1,000 steps on 32 GPUs at up to 60,000 rows (measured): 69 to 137 for 500 to 1,000 steps, twice that with a control |
| A5 | A temperature per table, fitted on held-out context rows | per-table calibration at inference | an upper bound of 1.9% on five tables, nearly all of it the grouped table, which held-out context rows cannot find; not pursued | per table, a few forward passes over held-out rows |
| A6 | A temperature form that is bounded in $n$, in the next training from scratch | architecture | it makes A1 unnecessary; its effect on error is not known | none by itself |
| A7 | Grouped splits in the prior | prior, retraining | the grouped tables (3 of the 22). At most what A1b measures, 1.1% of the yardstick, if the network learns to recognize them; no measured target on grouped tables below 100,000 rows | a stage-2-size run |
| A8 | A staged encoder or a row ICL that is not quadratic | from scratch | time; error not known | at least the 3,860 H100-h of the 1.5 recipe |

**A1. A cap on the temperature's key count.**
- *Mechanism.* Beyond the trained range, $a_h \log n$ makes every head attend to a smaller share of the context than the network was trained with (report §10.7, the probe). Reading $\min(n, n_{\max})$ instead of $n$ holds the share where training left it. Both attentions over rows must be capped together: capping either one alone is worse than capping neither.
- *Evidence.* Measured: every experiment of report §10.7. Read: other models bound this scale by construction (Causilo's bounded QASSMax, LimiX-2's truncated $(1 + w_h \log n)\beta_h$; report §9.3), and in language models "calibrating one temperature per model and length" repairs an "8–15%" miscalibration at 3.7 times the trained length (arXiv:2611.31113, abstract; another architecture and task).
- *To build.* An inference option of the model, the cap, and the value shipped with the weights. A change of the `tabsil` package, so a release decision. Below the cap nothing changes.
- *Where the cap sits.* 8,293, 20,000 and 50,000 keys are equal over five tables; a higher cap is better for ungrouped tables and worse for the grouped one (0.813, 0.877, 0.910 as the cap rises). 50,000 keys is the value proposed: it is the temperature of the 1.5 weights' best context, and no TabArena regression table has that many training rows, so TabArena does not change, by construction.
- *Two limits of that choice.* It was made on the five tables it was first judged on. And one cap has to serve both kinds of split, because the kind is not known at inference: for the cap at 50,000 instead of 8,293 the grouped table pays 12%.
- *Not for classification.* A cap at the trained maximum costs 7.0% on TabArena's eleven classification datasets above it, and 5% on four large ungrouped classification tables. Classification keeps its temperature.
- *The reads that decided it.* At 8,293 keys the cap is an equal of the 50,000-row context on all nine large regression datasets (0.936 against 0.939, shared contexts). At 50,000 keys the released weights read 500,000 rows and all rows of two tables without loss (0.986 to 0.996 of their 200,000-row values). As a setting, 200,000 rows per member with the cap against A0's 50,000 rows per member, it is level on the nine: 1.004 (interval 0.998 to 1.013), the eight ungrouped tables 1.000, the grouped one 3.8% worse, at 3.5 times the time.
- *Decision.* By its rule (at most 0.99 with the interval below 1 to replace A0) the cap is an equal alternative, and A0's short context stays for its speed. The cap is still worth building, as a device and not as a gain: with it a long context can no longer hurt regression whatever a caller sets, a million rows become readable in one context where A0 stops at 50,000 per member, and it is what carries any set of weights beyond its trained length (A2, A4). It does not lower the error of the default setting.

**A1b. The softest setting for large tables declared grouped.**
- *What was seen.* Every grouped table among the 22 prefers softer attention than it gets, in both tasks. In regression, `electric_motor_temperature_prediction` at 200,000 rows is 0.813 against the control with the temperatures held at 8,293 keys, 0.877 and 0.910 with the caps at 20,000 and 50,000, and 0.895 with a 50,000-row context: it is best at the lowest cap, where the four ungrouped tables are best at the highest. In classification the cap at 8,293 keys gains `covertype` 0.913 and `sepsis_prediction_1m` 0.947 and loses on each of the four ungrouped tables. At 10,000 rows, inside the trained range, temperatures 20% lower cost the four ungrouped regression tables 2% to 41% and gain the grouped one 10%.
- *What it is not.* A finding made after the fact on three tables, one of which was the example that raised the question. And nothing a model can do by itself today: whether the test rows come from other groups is not in the table.
- *To build.* An option by which the caller says so (a group column, or a flag), which holds the temperatures at the trained maximum for that table. A change of the `tabsil` package, so a release decision.
- *Can a benchmark pass it?* BeyondArena removes the information by design: "For label-per-sample datasets, we drop the group-index column to prevent models from overfitting to it during training" (arXiv:2606.30410 §5). The three grouped tables among the 22 are of that kind, and TabSil's harness has no code for groups, so TabSil gets the default. Whether the public leaderboard takes an entry that uses the group was not checked.
- *The read on other tables.* BeyondArena's 17 grouped datasets that run (263 splits), the 1.5 weights, every temperature times 0.8, against the 2026-12-04 run. Fourteen of the 17 have fewer than 100,000 training rows and played no part in the finding. The rule (report, appendix A): $G$ at most 0.98 with its interval below 1 on the fourteen means the option is worth building; level or worse means the preference belongs to long contexts. Result: on the fourteen $G$ 0.968 (interval 0.889 to 1.028), 9 better and 5 worse, with one dataset carrying the mean (`video_game_fps_prediction` 0.601) and the other thirteen level (1.004). The interval includes 1, so the condition is not met. The three large tables gain again (0.870, 0.901, 0.967). So the preference is one of large grouped tables. The option is worth building only for them, where its measured case is three tables, and A7 has no measured target on smaller grouped tables.

**A1c. The group identifier as a categorical feature.**
- *What it is.* The other way to tell the model about groups: keep the column that the benchmark drops and pass it as a categorical feature. A different prescription from A1b: the model sees that the test rows carry categories it has not seen, and no temperature changes.
- *Evidence.* Read: TabPFN-3.5's report puts the group back for its own models. "Simply passing the group id as a categorical variable helps every TabPFN model and we score TabPFN-3.5, TabPFN-3.5-Fast, TabPFN-3.5-Thinking and TabPFN-3 with it"; with it, "On grouped data including large tables, TabPFN-3.5 moves from 1187 to 1267 Elo (rank 9 to rank 4) and TabPFN-3 from 1078 to 1108" (arXiv:2609.17895 App. C.2.3). TabPFN-3 gains without a grouped prior, so the gain does not need one. Not measured for TabSil.
- *To build.* The harness has to keep the group column on label-per-sample datasets (it has no code for groups today); the model needs nothing.
- *Deciding read.* The 17 grouped datasets of the read above with the group column as a categorical feature, against the 2026-12-04 control: about 0.75 H100-h (the read above took 0.74). A1b's read found no general preference for softer attention below 100,000 rows, so this is a separate question, and the one with published evidence behind it. Not submitted.

**A2. The stage-3 weights as they are.**
- *Mechanism.* 2,000 steps on tables of up to 60,000 rows left every $a_h$ and every attention share where it was and changed how the rest of the network works at the sharpness of long contexts.
- *Evidence.* Measured (report §10.7); level on TabArena ($G$ 0.9995).
- *To build.* Nothing. Shipping them is a release decision.
- *Their reach.* 200,000 rows. At 500,000 they lose again, so by themselves they do not make a million rows usable. With the cap at their own trained maximum (48,600 keys) the loss at 500,000 rows is gone (1.022 against 1.162 on `rossmann_store_sales`): A1 and A2 combine.
- *Classification.* About 1% better than the 1.5 weights on six large classification tables at 200,000 rows, 6 of 6, most of it on the two grouped tables.
- *Deciding read.* A context of 200,000 rows per member for regression on the 9 large regression datasets against A0 at the same protocol (about 1.5 H100-h). Expected: between level and 1% better over the nine, the grouped table worse; A1's own gain with shared contexts did not carry over to this protocol. At most 0.98 with its interval below 1: worth a release as the weights for large tables. Level: A0 stays, and neither these weights nor a new stage (A4) have a measured case on large tables. Not submitted. It is the next read this document would run.

**A3. Wide tables without the host state.**
- *Mechanism and evidence.* Report §9.2: derived from the measured per-cell time and copy rates; TabPFN-3 does the staged counterpart (arXiv:2605.13986 §2.4.1). Not built.
- *To build.* A third path next to `_rows_interleaved_offload` that recomputes, with the equality tests the offload path has; optionally summaries from a row subset as an approximation, read against the exact path on the wide tables at 50,000 rows first.
- *Effect.* It removes a limit; it lowers no error. With it, a million rows of a 771-column table cost about 17 minutes per member before the row ICL.

**A4. A long-context stage, as short as suffices.**
- *What is known.* A stage 3 works: 2,000 steps removed the loss at 200,000 rows, and the trial's step 1,000 had already done so.
- *Evidence.* Measured (report §10.7). Read: TabICLv2's rank on datasets above 10,000 samples goes from 5.50 to 4.71 with its stage 3 (arXiv:2602.11139 App. B); Kumo-Tabular's stage 3 "adds at most 23" Elo on boards with few tables beyond its 60,000 rows (arXiv:2611.23001 §7).
- *Cost.* Measured for the trial's setup: 137 H100-h per 1,000 steps. A stage of 500 steps is 69 H100-h. Rows beyond 60,000 are extrapolated: the row ICL of a 200,000-row table costs about 11 times that of a 60,000-row one.
- *What length buys.* The loss began near 1.2 times the trained $\log n$ for the 1.5 weights and between 1.13 and 1.22 times for the stage-3 weights. By that, an uncapped million-row context needs training to 100,000 to 200,000 context rows ($10^{6/1.2}$ to $10^{6/1.13}$). A cap needs none of it. So the case for a stage is not reach. It is what the stage-3 weights have over the cap inside their range: 1.0% on the ungrouped regression tables (2.3% over the short context) and about 1% on classification.
- *How short.* The trial's step 1,000 is halfway through its cosine and at half its peak learning rate: recovery 0.95, each table within 1% of the end weights. So the candidate is a stage of 500 to 1,000 steps with its own schedule, 69 to 137 H100-h at the measured rate, and as much again for a control of the same steps on stage-2 tables. That a finished stage of that length does what the halfway checkpoint did is expected, not measured.
- *Decision.* What the stage buys is known from the trial with shared contexts: about 1% over the cap on ungrouped regression tables and about 1% on classification at 200,000 rows, nothing on TabArena, and no reach beyond a few times its length. Whether any of it survives a context per member is A2's deciding read, which comes first and costs 1.5 H100-h against the stage's 140 to 270. This document does not put the stage ahead of that read.
- *A variant, ranked below the stage: temperatures drawn in training, without long tables.* By the identity of report §10.5, drawing a factor $k$ per table and letting the temperatures read $kn$ keys trains on the sharpness of long contexts at the price of short ones.
  - One condition is measured: the same $k$ goes to the row ICL and to the column summaries of a table. A temperature that differs between the two is worse than no change, in either direction.
  - What it would give is not measured. Against expecting more than the cap (an argument, not a measurement): the target does not depend on $k$, so the best network under that training is the one whose output ignores it. It learns that sharpness beyond $\log n$ carries nothing, which is what A1 imposes without training, and it is the wrong lesson for real long tables, where more rows mean nearer neighbours. For expecting more: the stage-3 weights show that a network can learn to work at that sharpness, and this training shows it the same shares of the context. So its effect is somewhere from A1's to A2's, and where is not known.
  - If it is run, it is as a share of a stage with real long tables, and its test is whether the tables that gain from rows still gain.

**A5. A temperature per table.** Test-time adaptation was removed from the package earlier (PR #6) for adding time without a measured gain on the model of that day, so it is not proposed again without new evidence on the current model. The evidence here was new and specific: one scalar, the key count the temperatures read, moves the error of a large regression table by 10% to 50%, and its best value differs between tables. Read elsewhere: DiagScale "trains only 0.003–0.03% of model parameters and achieves gains comparable to full fine-tuning across three independently pretrained backbones" (arXiv:2610.12005 §1); TFM-Retouche trains an input adapter through a frozen model with a guard that "falls back to the unmodified TFM when adaptation does not improve" (arXiv:2605.06047 §3); Mitra-v2 fine-tunes per dataset in its released configuration (arXiv:2609.04540 §3.5). The cheapest test needed no new run: the best of the three caps per table against the best common cap, with more than 1% of $G$ as the bar for building a calibration step. Chosen per table on the test error, which is an upper bound, the caps give $G$ 0.886 against 0.904 for the best common one: 1.9% better, above the bar. But the grouped table is nearly all of it; on the four ungrouped tables the choice adds 0.1% over the cap at 50,000. And a fit on held-out context rows cannot find the grouped table's value: rows held out at random share their groups with the rest of the context, so they behave like a random split. What the 1.9% asks for is knowing that the test rows come from other groups, which is A1b's subject, not a calibration. A5 is not pursued.

**A6 to A8.** A6 follows from A1: a form that is bounded in $n$ by construction would not need a cap chosen after the fact; it matters at the next training from scratch, and the report's conclusion argues for it. A7 has this behind it: the three grouped tables among the 22 all prefer soft attention, in both tasks, and TabPFN-3.5 reports that its grouped prior moved that slice (arXiv:2609.17895 §3.3; its grouped results are with the group id passed to the model, App. C.2.3); nothing at TabSil's scale. A8 would give up the interleaved encoder that Kumo-Tabular's ablation ranks first, or replace the row ICL by a design whose regression accuracy no paper read for the report gives.

## 3. Track B: forecasting

| Rank | Candidate | Kind | Effect on W2 | Cost |
|---|---|---|---|---|
| B0 | The forecaster on the v1.2 weights (PR #70, on `dev`) | inference, done | measured: SQL Elo 1507 to 1583 on the 10 tasks | none |
| B1 | Wrapper features not yet measured: 12 seasonal periods; the target one season earlier as a feature | inference | not known | about 0.6 H100-h per arm (one fev run took 0.56) |
| B2 | The full fev-bench (100 tasks) for the 1.5 weights, the v1.2 weights and the pilot's | measurement | none; without it no forecasting candidate can be ranked | 5 to 10 H100-h per set of weights (`forecast-research.md`) |
| B3 | Sorted-split tables as a share of a stage-2-size fine-tune, against a same-steps control | fine-tune of all weights | between 0 and the pilot's 6% of SQL; on TabArena near zero by the derivation, unmeasured | about 10 H100-h at the pilot's scale, about 110 at stage 2's (`forecast-research.md`) |
| B4 | Forecaster-only weights (the pilot's) | existing weights | measured: SQL 5.7% and 6.4% lower than 1.5 (two seeds); 3% lower than B0 | none to train; a second weights file |
| B5 | Beyond the TabPFN-TS line: four mechanisms | prior, adapter or architecture | not known | below |

**B1.** The formulation cannot use the residual's memory (report §9.9). The one lag that needs no recursion over the horizon is the seasonal one: the target one period earlier is known for every horizon step up to a period. It is a wrapper change and is not in TabPFN-TS. The 12 periods are TabPFN-TS's current default. Each is one fev run against the default at the same weights; a candidate only if the suite's ratio is at most 0.98 with the window interval below 1.

**B2.** The 10-task suite cannot rank neighbours: its Elo interval is ±150 to ±230 (`forecast-research.md`), and a study of forecasting leaderboards finds that even the full boards' "ten displayed places" hold "fewer than two resolvable steps" (arXiv:2611.31619 §1). Before any forecasting training is decided, the weights in question are read on the 100 tasks.

**B3.** The frame is TabPFN-3.5's: temporal structure belongs in the general model's prior, and a general checkpoint then matches a forecasting fine-tune (arXiv:2609.17895 App. C.6). TabSil's cheap test of it is the mixed fine-tune that was never run: `sorted_split_prob` below 1 (PR #68) with the same steps for a control. Adopt for the next general weights if the fev ratio against the control is at most 0.97 with its window interval below 1 and TabArena is within the noise of two runs; if fev gains and TabArena loses, B4 remains the answer; if fev does not gain, B5.

**B4** is measured and waits for a decision on a second weights file (`forecast-research.md` §4).

**B5, by mechanism.** None is measured for TabSil.
- *Time in the general prior* (B3's frame): what TabPFN-3 and 3.5 did (arXiv:2605.13986 §2.5; arXiv:2609.17895 App. C.6). To build: a series generator or the dynamic-SCM form; B3 is its cheapest test.
- *Attention that knows order and the horizon.* ApolloPFN argues that TabPFN-TS "lacks appropriate temporal inductive biases" and adds "Full Attention for Horizon-Aware Forecasting" (arXiv:2603.15802 §1, §3; its numbers were not read). For TabSil this means test rows that see each other and positions over the rows, both changes of the row ICL and so a retraining.
- *An adapter on a frozen trunk.* Tafsut has adapter stages on a pretrained backbone (arXiv:2611.38847 §4; numbers not read). On TabSil the classification and regression weights would stay bit for bit, so TabArena cannot move. To build: a small module on the regression head's inputs, trained on series; the cheapest test is the pilot's setup with the trunk frozen (2 to 3 H100-h).
- *A sequence-native in-context forecaster.* Baguan-TS describes "sequence-native ICL on raw multivariate inputs" as the third way between tabularized features and sequence models (arXiv:2603.17439, abstract). That is another model, not a change of this one.

## 4. Across both tracks

- **The answer to W1 in one line.** Nothing measured here lowers the error on large tables by more than about 1%, against a gap of 7% to the leading method. Inference changes and a short long-context stage are safety and convenience (A1, A3) or small gains (A1b, A2, A4); a larger gain would have to come from a retraining whose effect is not known (A7, A8).
- **The order proposed.** For W1: A0 stays the setting. Build A1 as the device that makes long regression contexts safe; it buys no error. For grouped tables, A1b has a case on the three large ones only, and A1c is the open read (0.75 H100-h). Build A3. Before any long-context training, read A2 with a context per member (1.5 H100-h): the 1% that the stage-3 weights show with shared contexts may vanish as A1's 1.3% did, and then A4 has no measured case. For W2: B1 and B2, then B3.
- **A4 and B3 can share a control**: both are short stages of all weights at stage-2 or stage-3 sizes against the same steps without the change.
- **Not proposed:** separate models per task (no evidence at equal compute); a change of the regression head (regression is the stronger task on TabArena, and the head's bounds bind in forecasting, where B3 addresses the cause).
- **Smaller findings that need no decision now:** the target code saturates beyond a few standard deviations (report §4.7) and the prior clips targets at 4; a heavy-tailed prior exists unrun in PR #61. The first row ICL layer's temperatures have fallen to an average-everything regime (report §10.2).

## 5. Limits

- The yardstick values of section 1.1 are geometric means built from five regression and six classification tables at one shared context. None is a run of the 22 datasets. Whether the TabPFN-3.5 results in the yardstick's denominator were scored with the group id passed to the model, as that model's report does, was not checked; three of the 22 datasets are grouped.
- The cap at 50,000 keys was chosen on the five datasets it was first judged on.
- A1b was found after the fact on three tables.
- The stage-3 weights are one run of one recipe; their step-1,000 checkpoint is the halfway point of a 2,000-step schedule, not the end of a stage of 1,000 steps.
- Costs marked as extrapolated are not from a timing job on the setup that would run. The recompute path and the subset summaries of A3 are derived, not built.
- Everything else that limits the evidence is in the report's section 11.
