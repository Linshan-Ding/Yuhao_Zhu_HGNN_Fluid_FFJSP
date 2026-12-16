# Revision notes: review, restructure and polish rounds (2026-12-03 to 2026-12-04)

Scope: the manuscript `main.tex` with `sections/01-07`, and the supplement `supplementary/supplementary.tex`, in the
LaTeX repository. Standing decisions are in `decisions.md`. Every number comes from `scripts/make_tables.py`, and the
qualitative result claims are guarded by the assertions listed in `facts/results.md`.

## Round 1: logic and facts (author's own review against the code)

Each claim in the draft was checked against the code and the formal result files. Corrections:

- Data separation. The 720 shops that fitted the posterior priors are not part of the fingerprint check of the test
  generator (`design.py:excluded_streams`). Sections 4.2 and 5.1 and Supplement S5 now say that these shops have a
  seed of their own, and they no longer imply that the check covered them.
- Supplement Fig. S2 shows intervals at the factor levels, not per condition. The caption and Section 5.5 were corrected.
- Managerial insight (iii) generalized the decision times beyond the states where they were measured (main panel
  only). It was rewritten.
- S4: the statement about the DRL training curves was corrected. Smoothing applies only to the sampled episodes.
- Determinism: "training and evaluation are deterministic" became "evaluation is greedy and deterministic, and the
  training of PPR-AC uses deterministic algorithms".
- Proposition S3 says "at most one beam search per epoch". Proposition S2 uses ≥ in its threshold.

## Round 2: style and structure (machine checks of the skill)

`scripts/check.py` before the round:

- a code-side method name in the prose
- the abstract used a term that the text does not use
- too many italic emphases and three-item lists
- one paragraph without a concrete subject
- one over-long hyphen chain

All were fixed, and check.py reported "all checks passed" afterwards. The abstract went from 252 to 247 words.

Supplement layout:

- An overfull costs table now uses p-columns.
- The effects table is set in `\footnotesize`.
- An empty CAS abstract box was replaced by a real abstract that lists S1–S8.
- A float barrier keeps Fig. S2 after Table S6.

Word-cut target (10-15 %) not met. The body text shrank by less than 2 %. Hyperparameters that were stated twice
moved to Table S3. The sentences that remained carry reproduction details or results, and cutting them would have
removed facts that the later mock review asked for. Round 3 added words for the same reason (see below).

## Round 3: mock peer review (independent reviewer, recommendation "major revision")

The report was written by a separate reviewer and is summarized here. Decisions follow the standing decisions: no new
experiments, and every limitation is stated factually in the Conclusions.

| # | Issue | Decision | Where |
|---|---|---|---|
| 1 | Learning contribution not shown. Greedy schedule unchanged in training, disagreement discount not supported, untrained rule close to the final one. | No new runs. Highlight 3 now describes the mechanism ("sets the weight ... in each state") instead of a learning result. The title describes the design and was kept (approved outline). The claim "departs from it only on simulated evidence" was deleted because the bounded residual can override a⁰. The residual sentence was made exact. The S4 sentence that read a null result as support was removed. The Conclusions state that online training was not measured separately. | main.tex highlights; 04 §4.4; 05 §5.2; supp S2, S4; 06 |
| 2 | Superiority wording exceeds the statistics. | "Outperformed" replaced by "highest mean fulfillment rate". The PSL result is reported as tied on 51 shops with 22/17 on the rest. The criterion is called a decision rule, not a test. Exact sign tests were added to Table S6, and S7 explains that the bootstrap is about a tenth narrower. "Ahead at every level of every factor" was removed. Both 96-order, ρ = 1.6 conditions are now reported as favoring PSL. Insight (iii) was rewritten. "Closest to the optimum" was replaced by the gaps and the 1/7/0 split. "x% of the orders" became "a mean fulfillment rate of x%". | abstract; 01; 05; 06; supp S7; make_tables (A4, A11, A14 guards) |
| 3 | DRL comparison unequal and read causally. | The training and selection asymmetry is stated in §5.1. The causal sentences were deleted (DRL "thus did not surpass"; layout "unit that keeps its meaning"). Layout changes are reported for every family: rules and DRL fall, planners and PPR-AC rise. Retraining the baselines is not possible (no new experiments). | 05 §5.1–5.3; 06 |
| 4 | Posterior prior matched to the generator. | Stated in the Conclusions. S5 reports the prior shops (conditions jittered around the main panel), the rate grid and the order-count prior. Tests with a misspecified prior are listed as future work. | 06; supp S5 |
| 5 | Proofs. | S1: the state now includes the order identity. The assumption that the simulator, removal and π_c depend only on that state is stated. The path-independence argument replaces the implementation remark. "Exact" means per scenario and per continuation (abstract, highlight, Section 1, Section 6). The variance remark states its correlation condition. S2: σ(a⁰) = 0.045 by definition (verified in `agent/price_actor.py`), the statement is a necessary condition, and "working planner" became "complete decision rule, not evaluated". S3 is renamed "Size of the paired evaluation", with the other searches named. Section 4.3 now says "bounds the number of simulated decision epochs". | supp S2; main 04 |
| 6 | Formulation. | Model (3) is conditioned on v_s, with eligibility. The integer time map is justified in the text and in S5. Eq. (5) is restricted to orders with an idle eligible machine, and "dominating" was dropped. "ρ ≥ 1 exceeds capacity" was corrected. The number-of-tardy-jobs equivalence is stated, but no citation was added (literature check pending with the authors). | 03; 04; 02; supp S5 |
| 7 | Reimplementation details. | Supplement S3 gained an implementation paragraph taken from the code: PSL score, π_c search, price profiles, scenario sampling, network sizes, L_pop and PPO details, generated shops, rules and CP-SAT settings. Code release is an author decision (Data availability already points to the repository). | supp S3, S5, S6 |
| 8 | Acronyms and own designs. | SPT, SPT-CR, EDD, KOR, PSL and SA-GRL are spelled out in §5.1. PSL, KOR and SA-GRL are stated to be designs of this study. | 05 |
| 9 | Inconsistencies. | The text now names the eight price profiles and says that five feed the features. σ has one definition (§4.3 = Table S2). The 1/N reward versus the 1/√N training scale is explained in §4.5. Challengers come from four rankings in §4 and Fig. 1. "Epoch" now always means a decision epoch, and training is counted in episodes (text, Table S3, Table S5, Fig. S1). OR-Tools is cited as 9.11 (the version used). "Above 9.3 pp" uses a rounded-down bound. The ρ-gap is computed against the methods drawn in Fig. 4 (9.4 → 12.7 pp). The hardware sentence was replaced by "computing environment". | 04; 05; refs.bib; make_tables; figures |
| 10 | Table S1 incomplete, with clashes. | Generated from `facts/notation.csv`, now with 98 symbols. Clashes removed: group index g → Ω₁/Ω₂, a_t → â, W → 𝒲, branch letters in S2, GAE λ written as a parameter. (s,j) is set in math. The claim "one meaning throughout" was removed. | facts/notation.csv; make_tables |
| 11 | Hard-coded cross-references. | Kept, because the supplement is compiled separately for Elsevier. The "Section 3.2" reference now reads "Sections 3.2 and 5.1". | supp S5 |
| 12 | Timing. | S3 explains that sub-millisecond differences reflect implementation overhead. P99 or maximum times on the longer panels need new measurements (not done). | supp S3 |
| 13 | Literature. | Internal comment deleted. NR wording fixed. New citations await the authors' literature check (decision 2026-12-03). | 02 |
| 14 | Limitations. | Conclusions paragraph completed: matched prior, calibration conditions, development on the same generator, discarded late orders, wait rule, DRL final parameters. No limitation sentence in the abstract (authors' decision on selective disclosure). | 06 |
| 15 | Other. | The CRediT placeholder stays red until the authors supply roles. Depositing the study specification is an author decision. The highlight no longer counts the variants. | main.tex |

Items that need new experiments are recorded, not done:

- PSL with the simulation budget of PPR-AC
- the untrained and the prefitted network
- DRL baselines trained on the generated shops with checkpoint selection
- misspecified or non-Poisson demand
- P99 latency on long streams
- α and β on test states

All of these appear as limitations or future work in Section 6.

## Round 4: code-fact check of the implementation details

A separate pass compared every implementation statement with the code (`environment/env.py`, `agent/rules.py`,
`agent/causal_six.py`, `agent/resource_prices.py`, `agent/paired_dispatch.py`, `agent/_causal_six_population.py`,
`scripts/experience_graph_learning.py`, `scripts/resource_price_learning.py`, `scripts/paper_study/training.py`,
`scripts/build_tree_corpus.py`, `scripts/intervention_learning.py`, `environment/offline_cpsat.py`). Corrections:

- SPT-CR. Ties follow the list order of the simulator (product and stage, then critical ratio at least 1.5 first,
  then slack). The old wording "critical-ratio tie-breaking" and the old Table S4 row put the ratio the wrong way
  round. EDD and SPT rows now state their full tie order.
- Corpus. 18,034 is the number of candidate actions, of which 7,124 have a measured number of later on-time
  orders. The counts are macros (`CorpusShops`, `CorpusStates`, `CorpusActions`, `CorpusMeasured`) read from
  `price_returns.{json,npz}`.
- Training. All twelve fixed-shop episodes of a batch, the two greedy ones included, enter the experience graph.
  PPO returns are undiscounted returns to go divided by sqrt(N) (the reason, comparable 24- and 96-order shops, is
  now stated), the paired loss is a clipped policy gradient on 48 drawn decisions with advantage x T/32, and
  L_pop uses 72 states online. Algorithm 2 starts from the best score (-1, -1), so the first checkpoint is always
  kept, and the selection rule is lexicographic.
- pi_c. A state without a legal wait and without two assignments that share an order or a machine is resolved by
  the list order. Otherwise the beam search ranks actions by the shaped value of Eq. (S2).
- Supplement S3 is now "Implementation details" with five subsections: network sizes, pi_c and the shaped value,
  the eight price profiles, the PSL prior score (Eq. S3, referenced from Table S4), scenario sampling (Sobol seeds,
  39 dimensions, stream-end probability, g-bar with the catalog takt), the prefitting and PPO losses, and the timing
  protocol (first and last contested state of every SPT schedule, timed call includes the observation build).
- Supplement S5 now reports the perturbation of the 720 prior shops (rebuilt by `audit_population_splits.py`),
  the rate grid, the order-count prior (`PriorSizeMass` = 97.9 % on 21 to 104 orders), the rule that makes 71 of
  the 125 generated shops of a seed exact main-panel conditions (`GenShopsExact`), the integer time map with its
  proof sketch, and the CP-SAT settings (one worker, 300 deterministic units, 1,800 s, OR-Tools 9.11.4210, replay
  check of every schedule).
- Section 5 notes that the shared order-count prior puts 0.2 % of its mass on streams of 128 or more orders, and
  Section 6 that 71 of the 125 generated training shops use main-panel conditions exactly.

## Final machine checks

- `make_tables.py`: 331 macros, all assertions hold.
- `check.py`: all checks passed.
- Main text: 17 pages including the highlights page. Limit 20.
- Supplement: 18 pages, no overfull boxes, undefined references or float warnings.

# Round 5 (2026-12-05): seven requests of the authors

Requests: (1) no supplementary material, no 20-page limit; (2) formal vocabulary of SCI papers; (3) abstract in
the style of Nature and top journals, possibly without specific numbers; (4) one merged and more detailed algorithm,
"Training procedure of PPR-AC"; (5) more method schematics with icons; (6) more data figures, including training
curves; (7) remove or move redundant content and tighten wording. Decisions are recorded in decisions.md.

## (1) One manuscript with appendices

- supplementary/ is deleted. Its content moves to `appendix/a-f` of main.tex in the Elsevier style ("Appendix A.",
  equations (A.1), Table A.1): A Notation, B Properties of the paired evaluation (three propositions with proofs),
  C Implementation details (C.1 to C.5), D Instances, priors and offline model (D.1 to D.3), E Baseline
  specifications and training cost, F Paired statistics on all panels.
- The table of the four panels (formerly tab-generalization) becomes tab-overall with the gap to the CP-SAT optimum
  and the median decision time, so the former Tables S8 and S10 are no longer needed. Tables S7 (ranking) and S9
  (conditions) are replaced by Figs. comparison and conditions.
- The training curves (former S4) return to the main text as Section 5.6 Training dynamics.
- Result: 34 pages including the title and highlights pages, about 20 pages of main text.

## (2) Vocabulary

- "shop" for a problem instance becomes "instance" everywhere (text, tables, figure labels, fact lists, glossary,
  notation and feature tables). The physical system remains "the shop".
- Informal verbs and phrases replaced (e.g. "keeps" by "enforces" or "renders", "earns nothing" by "contributes
  nothing to the objective", "the goal is the largest" by "the objective is to maximize"). The style checks of
  check.py pass (no hyphen chains, list budget, ", so" density).

## (3) Abstract

- Seven steps of a Nature summary: background, need, gap ("However"), "Here we" with the method name, two method
  sentences, results, implication. 248 of 250 words.
- Partly adopted: results are summary claims ("highest mean ... against 12 baselines", "performed best on unseen
  layouts") plus two anchor numbers that need no explanation, the lead over every rule and DRL scheduler (more than
  `DRuleDRLFloor` = 10 pp, rounded down so that the claim stays true) and the median decision time. Reason: the skill
  rule and applied-journal practice; a claim of superiority without any magnitude invites the reviewer to ask for one,
  and Nature-family abstracts also state one or two key quantities.
- Highlights rewritten (longest 78 of 85 characters); no term defined only in the main text.

## (4) Algorithm

- Algorithms 1 and 2 merge into Algorithm 1 "Training procedure of PPR-AC" (48 lines, one page): the function
  DECIDE (query set, posterior update, Sobol groups, branch loop with union-find merging, statistics, network, logit)
  and the two training stages (750 prefitting steps; 125 online batches with fixed and generated episodes, experience
  graph, eight AdamW updates of the five loss terms, checkpoint selection with a lexicographic score). Every step was
  checked against scripts/paper_study/training.py and scripts/resource_price_learning.py.

## (5) Method schematics

- Icon library `paper_assets/figures/scifig-icons.tex` (fontawesome5, one icon per entity type).
- New: Fig. problem (Section 3), Fig. posterior, Fig. network, Fig. pipeline. Redrawn: Fig. framework and Fig.
  paired. All six pass figcheck with 0 FAIL and 0 notes and are designed at most 162 mm wide.

## (6) Data figures

- New scripts with exported data (`paper_assets/figures/data/fig-*.csv`): plot_comparison (forest plot and W/T/L
  bars), plot_instances (per-instance scatter against PSL, KOR, SPT-CR and PPO), plot_generalization (layout
  dumbbell, gap to the optimum per small instance), plot_conditions (heat maps of the 18 conditions), plot_training
  (training curves, diagnostics, training fit against test result), plot_efficiency (fulfillment against time, time
  distributions, time against the order count). plot_factors keeps its design with the new wording.
- Superseded: plot_transfer, plot_s_cells, plot_s_training and their outputs.
- New guarded claims A18 to A23 in facts/results.md, each with an assertion in make_tables.py, and the macros
  TrainFirst/LastDRLMin/Max, WitnessFirstOurs, NDRLFitAbove, LeadCondMin/Max, NCondDRLTight, NCondRuleLoose,
  TimeOursFirst/Last and DRuleDRLFloor.
- No new training or evaluation runs: every figure reads the frozen formal results.

## (7) Redundancy and typesetting

- Section 5 rewritten around the figures; repeated statements across 5.2 to 5.7 removed; the managerial insights gain
  item (iii) on the due-date dependence of the strongest rule or DRL scheduler.
- hyperref `hypertexnames=false` removes the duplicate link targets that the CAS float code produced (25 warnings),
  and microtype removes the last underfull line. The log has no overfull, underfull or undefined warnings.

## (8) Float placement (page map checked after compilation)

- Cause of the delayed floats in Section 5: the float barrier before Section 5 had to flush Algorithm 1 onto a page
  of its own, so Section 5 began on a fresh page on which placeins suppresses top floats. Algorithm 1 now follows the
  first paragraph of Section 4.5 and is set before the barrier is reached.
- Sources moved up to the paragraph that first cites them: Table 1 (after the first paragraph of Section 2.1), Table 3
  (directly after Table 2), Fig. comparison (directly after Table 4). No float carries a position specifier.
- Fig. training reduced from 99 mm to 91 mm in height, and the caption of Table 5 shortened, so that Fig. conditions
  and Fig. training, and Table 5 and Fig. generalization, each share a page.
- Appendices: Table A.1 uses wider meaning columns (fewer wrapped rows), and Table F.1 names the panel in its own
  column instead of a group row, with a shorter caption; both now fit at the top of a page. The float barriers
  between the appendices were removed (the one before Appendix A and the one before the references remain), which
  removed three part-empty pages; check.py reports the resulting appendix floats as notes only.
- Result: 32 pages; every main-text float is set on the page of its first citation or the next one, except Table 6,
  which is first cited in the last lines of a page and set two pages later, on the page after most of its
  discussion. The only part-filled page is the last page of appendix text before the two table pages.

# Round 6 (2026-12-05): the supplementary ablation, reported as it is

Decision of the authors (revision/decisions.md): the untrained network rule enters the ablation as PPR-AC w/o LC, the
independent panel of 90 new instances enters the manuscript, and the main line becomes posterior paired evaluation plus
a learned calibration, with the learned part stated as a small gain that is not separated from zero. Title, abstract,
highlights, contributions and conclusions follow.

## Data and generator

- make_tables.py reads docs/paired-paper/fixed-head-ablation: published/paper_assets (ranking, paired effects,
  conditions, case means, seed scores, latency samples) and independent/paper_assets with independent/panel/index.csv.
  Every formal row must recur unchanged in the published files, whose only extra rows belong to PPR-AC w/o LC, and
  the streams of the independent panel must be disjoint from those of the formal panels; the script stops otherwise.
- PPR-AC w/o LC is a third variant in Tables 3 to 6 and F.1 to F.2; the training rows (Table E.2, Fig. training)
  exclude it, because it is not trained. Its decision times come from the same 180 common states and are added to
  the formal timings, not merged into them (NLatSamples still counts the formal timings only).
- Guarded claims: A1 now compares PPR-AC with the external baselines and fixes the best method of each panel
  (PPR-AC w/o LC leads on the longer streams by less than 0.05 pp, so it is bold in Table 5); A4 and A22 include the
  variants; A24 to A29 are new (facts/results.md). 403 macros, all assertions hold.

## Manuscript

- Title "Posterior paired scenario evaluation with learned calibration for on-time order fulfillment in dynamic
  flexible flow shops", short title and submission.yaml changed together; the title page was regenerated.
- Abstract (249 of 250 words): the result sentences now give the cost of removing the paired simulation (main panel
  and new layouts) and the small, non-separated gap of the untrained network (main panel and the 90 new instances),
  and the last sentence draws the conclusion that simulation on posterior scenarios, more than the learning, drives
  on-time fulfillment. Highlights 4 and 5 state the same.
- Introduction: one sentence on why the untrained network allows the separation; contribution 3 restricted to the
  external baselines; contribution 4 on the ablations at equal simulation budget.
- Sections 4.4 and Appendix B name the untrained rule as the variant without learned calibration and say that it was
  evaluated after the formal study.
- 5.1 introduces the independent panel and the three variants; 5.3 states the ranking against the external baselines
  and among all methods; 5.4 is rewritten with Table 6 and the new Fig. ablation: removal of the posterior paired
  evaluation, removal of the learned calibration on all five panels (with the two small instances of one condition
  and the win/loss record on the new layouts stated separately), the disagreement discount, and the split of the gap
  to PSL into the learned calibration and the untrained rule minus PSL (A27 checks that the printed numbers add up).
- 5.6, 5.7 and 5.8: the training section notes that the result rests mainly on the shared simulation, 5.7 gives the
  decision time of the untrained rule, and managerial insight (iii) recommends deploying the untrained rule before
  training, with the training time per seed and the expected gain of training.
- Conclusions: the summary of the ablation and five new limitations (learned calibration not separated from zero,
  small-instance result on two instances, post-hoc evaluation, independent panel limited to the main design,
  prefitting and online training not separated) and one direction for further work.
- Appendices C (timing of the untrained rule), D (the supplementary study in the development history) and F (Table F.1
  split into F.1 and F.2, with a note on the zero-width interval of the small instances).
- Signed macros used as magnitudes after "exceeded ... by" or "gain is" were replaced by unsigned ones
  (DAbsPSL, new DAbsLayoutPSL).

## Figures

- New plot_ablation.py (Fig. 10): (a) change of the mean when one component is removed, with intervals, one marker
  per panel; (b) win/tie/loss counts on the main panel and, for PPR-AC w/o LC, on the independent panel. Data in
  data/fig-ablation.csv.
- plot_comparison and plot_generalization include PPR-AC w/o LC (paperdata.METHODS_ALL, effects_all, eta_all);
  fig-generalization is 58 mm instead of 60 mm high, so that it shares a page with Table 5 (at 56 mm the tick labels
  of panel (a) collide).
- All figures pass figcheck with 0 FAIL.

## Float placement

- Table 5 and Fig. generalization, and Table 6 and Fig. ablation, each share a page after shorter captions.
- The two added sentences in Section 4 pushed Fig. pipeline two pages behind its citation; its source now precedes the
  paragraph on the behavior policy, and it is set on the page where Section 4.5 begins.

## Final checks

- latexmk: 33 pages, no error, no overfull or underfull box, no undefined reference.
- check.py with PAPER_ROOT: all checks passed (abstract 249/250 words, highlights within 85 characters, glossary
  restrictions, contributions without parentheses or references).
- Page map: every main-text float is set on the page of its first citation or the next one. Page 31 (the end of
  Appendix F text) is about three quarters full; the appendix tables follow on their own pages.

# Round 7 (2026-12-05): title and abstract

Request of the authors: a title that names the main method with its learning element, and a title and abstract built
on the highlights of the paper. Three titles and one abstract were proposed; the authors chose title C and asked that
the abstract not report the untrained network.

- Title "Deep reinforcement learning grounded in Bayesian scenario simulation for on-time order fulfillment in dynamic
  flexible flow shops" (17 words), short title "Deep reinforcement learning grounded in Bayesian scenario
  simulation"; submission.yaml and the title page follow.
- Abstract (249 of 250 words), in the order background, need, gap, "Here we", two method sentences, results,
  implication. Gap: DRL schedulers react to the current state, rollout planners rely on a few noisy sampled futures.
  Results: higher mean than all 12 baselines on each of the four test sets (A1); a lead of more than 10 pp over every
  rule and DRL scheduler on the main test set with no instance lost to them (A3) at a median decision time of 35.9 ms;
  a lead of more than 22 pp over them on unseen layouts; the smallest mean gap to the full-information optimum on the
  small instances, 5.9 pp (A5); the ablations' attribution of the lead over the lookahead planners to the paired
  posterior simulation. Closing sentence: grounding learned policies in simulated futures yields schedulers that
  remain effective beyond their training layouts.
- New macros DRuleDRLFloorLayout (the lead over every rule and DRL scheduler on the new layouts, rounded down, with an
  assertion that "more than" stays true) and GapSmallOursShort; A5 now also checks that the gaps cover every method,
  so "smallest of all methods" includes the variants. 405 macros, all assertions hold.
- Highlights: "Deep reinforcement learning grounded in Bayesian scenarios of the order stream" replaces the first
  highlight, and "An actor-critic learns in each state how far to trust the simulated gains" replaces "Learning to weigh
  the simulated evidence adds only a small, uncertain gain". Keywords: Deep reinforcement learning, Actor-critic,
  Bayesian posterior, Scenario lookahead, Paired simulation, Dynamic flexible flow shop, On-time order fulfillment.
- Introduction, contribution 2 and the first paragraph of the conclusions name PPR-AC a DRL scheduler grounded in
  Bayesian scenario simulation. Contribution 4, Section 5.4 and the conclusions still report the learned calibration
  as a small gain not separated from zero.
- Checks: latexmk 33 pages without overfull, underfull or undefined warnings; check.py all checks passed (abstract
  249/250, highlights at most 78/85 characters, 7 keywords, title 17 words); page map unchanged.

# Round 8 (2026-12-08): framework figure

Request of the authors: give the framework figure (Fig. 2) richer, more pictorial elements than the other method
schematics, because it introduces the whole method, and rebuild its layout so that it looks professional.

- Layout: three tinted zones from left to right, the shop at epoch t (environment), the posterior paired evaluation
  and the learned calibration. Each step is a white card with a header band, a numbered badge and a drawn glyph;
  steps 1 to 4 (query set, posterior scenarios, paired closed-loop simulation, exact paired differences) fill a 2 x 2
  grid, step 5 (calibrated actor-critic) sits below the card on the training of theta, and step 6 (arg max of the logit:
  dispatch or wait) sits on a lane below the zones that closes the loop back to the shop at the next arrival or
  completion.
- Glyphs: arriving and future orders, three stages with busy machines, an idle machine and waiting orders; a dashed
  prior and a filled posterior; two Sobol groups of scenario timelines with arrivals; three colour-coded branches with
  shared arrivals, the continuation policy and a merge; group-mean bars with the formulas of mu-hat and l-hat; an
  attention network with the outputs alpha, beta, psi and V. Branch colours match the action chips of step 1 and the
  bars of step 4. Terms follow the manuscript (query set, guide term, paired advantage, checkpoint selection).
- The one-icon-per-node rule of the schematics keeps holding for Figs. 1 and 3 to 6; scifig-icons.tex records the
  exception for Fig. 2.
- figcheck: 0 FAIL, 0 note. The first draft (80 mm high, six-line caption) pushed Fig. 3 and the floats of Section 5
  back (35 pages, five floats two or three pages after their citation); the final figure is 71 mm high with a
  four-line caption, and the page map is again that of round 7 except that Fig. 3 now sits on the page after its
  citation.
- Caption: the steps are named ("In steps 1 to 4 ...", "In step 5 ...", "in step 6 ...") instead of bare numbers in
  parentheses, which could be read as equation numbers.
- Checks: latexmk 33 pages without overfull or underfull boxes; check.py all checks passed; build_all.py all figures
  0 FAIL.

# Round 9 (2026-12-09 to 2026-12-10): simulated ESWA review

Input: a simulated review by another model to the standard of Expert Systems with Applications, recommending major
revision for five reasons. The authors approved a restructuring plan (decisions.md, 2026-12-09) with three choices:
evaluation-only experiments without training, submission to ESWA, and PSL presented as the fixed-rule version of the
framework, with claims of superiority restricted to the 11 external methods. Each point below reads comment, change,
evidence.

## Point by point

1. The DRL claim exceeds the evidence (the learned calibration is not separated from zero). Accepted.
   - Change: the paper is rebuilt around Bayesian paired scenario simulation. New title "Learning-calibrated Bayesian
     paired scenario simulation for on-time order fulfillment in dynamic flexible flow shops", short title
     "Learning-calibrated Bayesian paired scenario simulation"; Section 4 is titled the same, and 4.4 "Learned
     calibration with an actor-critic". The learned calibration is reported as a calibrating layer whose net effect is
     not separated from zero; "Deep reinforcement learning" leaves the keywords for "Scenario simulation" and "Learned
     calibration".
   - Evidence: the evidence ladder (Section 5.4, Fig. ladder, Table decomposition, Table app-ladder; docs/paired-paper/
     revision/ladder.csv). On the main panel the lead of 10.45 pp over the strongest rule or DRL scheduler splits into
     8.58 (closed-loop rollout of the arrived orders), 1.52 (posterior future orders simulated in pairs), 0.13 (wider
     paired query) and 0.23 [-0.07, 0.54] (learned calibration); the steps add up exactly (A30, A40). The calibration
     changes the decisions in 94% of the main-panel runs (A33) while the mean barely moves.
2. The lead over PSL is small and bought with about five times the computation. Partly accepted.
   - Change: PSL is the fixed-rule version with the narrow query, PPR-AC w/o LC the fixed-rule version with the wide
     query (Table methods, Section 5.4). The 0.36 pp of PPR-AC over PSL is reported as the budget-accuracy trade of the
     wider query and the calibration inside the framework; the text discloses that PSL was one of the 12 registered
     comparisons and that the criterion holds in all 12 (A2), and the tables keep the criterion column. Decision times
     of the test runs are now reported per panel (Section 5.8, Table resources): 167 ms on the main panel, 394 ms on the
     longer streams and 27.3 s on the new layouts, five times PSL (A32).
   - Evidence: the mechanism is supported by the external comparisons (KOR +1.88 pp, every rule and DRL scheduler more
     than 10 pp) and by the independent panel (E2), where PPR-AC exceeds PSL by 0.51 [0.20, 0.83], KOR by 2.00
     [1.53, 2.49] and the rules by 11.3 to 14.4 pp (A45).
3. Training resources and model selection differ between PPR-AC and the DRL schedulers. Partly accepted.
   - Change: a resource table (Table resources) lists prior fitting, training data, training, selection, hours per seed
     and time per decision of every method; the 720 instances of the prior fit and the overlap of the generated training
     instances with the test conditions are disclosed. No DRL scheduler was retrained.
   - Evidence: the untrained PPR-AC w/o LC is above every rule and DRL scheduler on each panel, on the main panel by at
     least 10.2 pp, and above KOR on three panels (A31); KOR uses neither prior nor training and is still 8.58 pp
     ahead of the strongest of them on the main panel (Fig. ladder a).
4. The prior was never tested against demand that departs from it. Accepted.
   - Change: E1, a registered prior-departure panel (Section 5.5, Fig. shift, Table shift, Table app-shift; appendix D):
     a control from the prior's own model and five departures (bursty arrivals, a skewed mix, a higher load, a load
     drift, due-date allowances outside the prior), 20 paired instances each, run with PPR-AC w/o LC, PSL, KOR and the
     three rules.
   - Evidence: the registered primary criterion holds in 4 of 4 comparisons (A34). Pooled over the 100 departure
     instances PPR-AC w/o LC exceeds KOR by 1.77 [1.31, 2.25] pp (56/35/9) and the rules by 8.5 to 12.3 pp, in every
     departure the interval lies above zero (A36), and it is not separated from PSL, +0.21 [-0.17, 0.56] (A35). Bursts
     and the higher load lower every method (A37) and KOR, which uses no prior, at least as much (A39). PPR-AC itself
     was not run on E1; the trained runs can be added with run_prior_shift.py --trained once the formal weights are
     available.
5. The paper is not to be rejected. Accepted: the strengths stay (exact paired differences under the continuation
   policy, the registered protocol, the full-information optimum on small instances) and are stated in the conclusions.

Further corrections found while checking the review: contribution 4 no longer claims an equal simulation budget for
PPR-AC w/o PE; the abstract attributes the lead through the evidence ladder instead of the comparison with PSL;
highlight 2 is qualified by "under a continuation policy"; "on-time rate" is replaced by "fulfillment rate" throughout (glossary); Section 5.7 now agrees
with Section 4.5 on the source of alpha and beta; the small-panel statements name the one condition they rest on.

## Manuscript

- Front matter: abstract 247 of 250 words without PSL, KOR or w/o terms; five highlights of at most 79 characters;
  seven keywords; title page regenerated.
- Section 5 has nine subsections: setup, comparison with external methods, generalization, versions and ablations,
  demand departing from the prior (new), instance factors, training dynamics, computation, data and budgets (new) and
  managerial insights. Section 5.3 closes with the four-panel comparison and the independent-panel replication (E2).
- New floats: Fig. ladder (evidence ladder per panel), Fig. shift (E1), Table decomposition, Table resources, Table
  shift and the appendix tables app-ladder, app-untrained and app-shift. Fig. ablation is removed; its content is in
  Fig. ladder and Table ablation. Fig. 2 names its middle zone "Bayesian paired scenario simulation".
- Deviation from the plan: Fig. generalization compares the new layouts with the main-panel instances of the same
  conditions instead of adding the independent panel, which is a replication of the main design and appears in the
  four-panel table, the ladder and appendix F (A4, A41).
- Appendix C records the second machine of the later runs and its reproducibility gate (23 replays matched; times are
  not comparable with the cluster); appendix D the E1 design and exclusions; appendix E the resources; appendix F the
  new effect tables.

## Experiments and records

- Code commits: ff981fc6 (registration of E1 and E2 before any result), 9a1e0066 (E2 published), 45e8f573 (E1
  published), 15ad363b (ladder and untrained comparisons from the published rows). The frozen files and the study
  digest 7543ce12 are unchanged.
- make_tables.py: methods grouped into external methods, versions and ablations; assertions A30 to A45 added and the
  older messages reworded; facts/results.md lists all 45 claims.

## Layout and checks

- Five tables were too wide in the first build (tab-panels 50.7 pt, tab-ablation 30.5 pt, tab-shift 37.9 pt,
  tab-decomposition 20.3 pt, tab-resources 3.7 pt); two-row headers and narrower columns fixed them.
- Floats: the cas-sc class places tables and figures at the top only, and the FloatBarrier before Section 5 ends with
  \suppressfloats[t], so three tables and one figure first landed two pages after their citation. Shorter purposes in
  Table panels (244 pt to 156 pt high) and a later first citation of Table overall fixed this; every main-text float now
  sits on its citing page or the next.
- Figures: the labels of Fig. efficiency use leader lines and the legends of Fig. ladder sit on their own row.
- Final state: build_all.py 15 figures 0 FAIL; make_tables.py 762 macros, all assertions hold; latexmk 40 pages without
  overfull, underfull or undefined warnings; check.py (venue eswa) all checks passed.

# Submission package (2026-12-11): cover letter

- make_submission.py now also writes submission/Cover_Letter.tex from submission.yaml (template
  paper_assets/templates/Cover_Letter.tpl.tex) and compiles it with the title page; submission/ holds the two .tex
  files and their PDFs only. The letter loads macros/results.tex, so its numbers are those of the manuscript.
- Letter: submission sentence, summary (problem, idea, three components, result), journal fit and significance,
  declarations (originality, approval by all authors, competing interests), signature of Lei Yue as the first
  corresponding author. Body 414 words (check.py item 28: at most 420); the generator now counts words as check.py does.
- The fit paragraph cites papers of ESWA only (the authors' request of 2026-12-11; decisions.md): Zhang et al. (2026),
  Liu et al. (2026) and Xu et al. (2026) for deep reinforcement learning schedulers that act on the current shop
  state, and Battistotti et al. (2025) for rollout and Monte Carlo tree search. They replace the reviewed literature
  of the first version (Luo 2020, Song et al. 2023, Liu et al. 2025, Bertsekas et al. 1997), which stays in refs.bib
  because the manuscript cites it. The first sentence says "Several recent", because the search also found ESWA
  methods that combine learning with search or simulation. Search, screening and verification are recorded in
  docs/sota-search-log.md and docs/sota-table.csv. The significance follows Section 5.9 (ii) and (v).
- make_submission.py writes hyphenated given names as Elsevier initials (Zi-Qi becomes Z.-Q.). check.py counts the
  keys that the letter cites ({cite:key} in submission.yaml, comment lines skipped) as cited, fails on a letter key
  missing from refs.bib and notes the keys cited only by the letter. The manuscript's bibliography is unchanged
  (36 entries, byte-identical main.bbl, 40 pages).
- Declarations have one source: competing interests, data availability and AI use moved from
  sections/07-declarations.tex into submission.yaml and reach the manuscript as macros (the printed text is unchanged).
  The letter repeats only the three statements listed under declarations.letter.
- Contribution 4 of the introduction now counts the 100 instances that depart from the prior (NShiftDeparture), not
  all 120 of E1, which include the 20 controls.
- stylecheck.py accepts make-to-order, make-to-stock, assemble-to-order and engineer-to-order as fixed phrases.
- The letter compiles in submission/ (make_submission.py) and from the repository root (Overleaf, latexmk with or
  without -outdir=submission); the three builds give the same text.

# Round 10 (2026-12-16): method schematics

Request of the authors: give Fig. 1 richer and more pictorial elements than the other schematics, because it shows the
problem, and rebuild its layout; restructure the layout of Figs. 2 to 6 in a scientific palette and style, and add drawn
elements and icons in moderation for readability.

- Style: a role palette in scifig-preamble.tex (shop blue, posterior violet, paired evaluation teal, learning orange,
  alert red, outcome green, neutral grey; a dark, a middle and a light shade each) and shared styles for panels, cards,
  key blocks, badges, chips, flows and loops. A new glyph library, scifig-glyphs.tex, draws the products A, B and C (cube,
  cylinder, hexagonal bar), machines with a status lamp and a progress bar, buffers, order tickets, arrival marks, a
  monitor, a clock, a truck, a bin and a no-entry sign. The product shapes and the role colours mean the same in every
  schematic. The icons of scifig-icons.tex take the role colours; the data figures are unchanged.
- Fig. 1 (problem, 63 mm high): the order stream as tickets (product and due date) with their arrival marks on a time
  axis and a future order; the scheduler at a workstation, which observes H_t and dispatches the waiting order s to the
  idle eligible machine m_21; three stages with buffers and eligible parallel machines, busy and idle, and a no-entry
  sign on m_22, which is not eligible for the product of s; the three outcomes (on time, late, removed) with their
  conditions and a ring chart of the fulfillment rate eta; a legend row. The caption names the no-entry sign and the
  removal of a waiting order that can no longer meet its due date.
- Fig. 2 (framework, 70 mm): the three zones of round 8 in the new palette with redrawn glyphs; caption unchanged.
- Fig. 3 (posterior, 54 mm): the public history as a time axis with arrivals in product colours, the statistics Y and Z
  and the product counts; the fitted priors; four rows of the posterior (arrival rate on a grid of 48 with its density
  formula, end of the stream, Dirichlet product mix, allowance scale on 32 grid points), each with a small plot; the two
  scrambled Sobol groups as raster plots of eight scenarios each, and one scenario omega enlarged with its future orders
  up to the horizon. Caption unchanged.
- Fig. 4 (paired evaluation, 48 mm): the state at epoch t (one busy and one idle machine, two waiting orders); the
  branches of a^0, a^1 and a^2 with the shared future arrivals of omega, decision points, the merge of equal public
  states and the counts G of orders on time; the paired differences of a^1 in all 16 scenarios as tiles, with the group
  means 0.75 and 0.25, the paired mean 0.50 and the conservative value 0.25. The caption says how the two statistics are
  formed from the tiles and that the counts and differences are illustrative.
- Fig. 5 (actor-critic, 59 mm): the feature matrix (28 state and action features, 9 scores) and three rows: the
  per-action path (embedding, self-attention, transition block, preference over five atoms), the state path (pooling,
  heads of alpha and beta) and the critic; edge labels give the layer widths, and the paired statistics and the planner
  score reach the logit along the top. The caption names the rows and the path along the top.
- Fig. 6 (training pipeline, 61 mm): stage 1 (prefitting on the corpus), stage 2 (125 online batches: 12 episodes on
  I_0 with the experience graph and the best schedule, the generated instance with a reference run and two sampled
  episodes, the weighted loss whose five terms sit at the height of their inputs, eight AdamW updates and the dashed
  loop to the next batch) and the checkpoint selection on 18 calibration instances. The caption names the dashed loop.
- figcheck: every schematic 0 FAIL and 0 note. One overlap that figcheck cannot see, because the line was drawn before
  the text, was found by eye and fixed: in Fig. 4 a bracket crossed the two counts G. The tiles of Fig. 4, whose digits
  PyMuPDF merged into one text line, are written column by column, so each digit is checked on its own.
- Float placement: Fig. 4 grew by 5 mm and Fig. 6 first went two pages after its citation, behind Algorithm 1. Its source
  now follows that of Fig. 5, so both are queued together; Figs. 5 and 6 share a page, as in round 9, and Fig. 6 stands one
  page before its first citation. Every other main-text float keeps its page of round 9.
- Checks: build_all.py all figures 0 FAIL; latexmk 40 pages without overfull, underfull or undefined warnings; check.py
  (venue eswa) all checks passed.

# Author order (2026-12-16)

- submission.yaml: the entries of Tao Zou and Lei Yue are swapped, so the list ends with Tao Zou and Lei Yue, both
  corresponding authors with the affiliations a and b. make_submission.py rewrote the author block and the CRediT
  statement of the manuscript and the title page (author list, contact lines and biographies in the new order).
- Cover letter: signatory: Lei Yue keeps the signature unchanged, as the authors confirmed; with the field empty, the
  letter would be signed by the first corresponding author, now Tao Zou. The letter is dated 16 December 2026, the day it was generated; its body is
  unchanged (414 words).
- Checks: latexmk 40 pages without overfull, underfull or undefined warnings, every float on the page of the previous
  build; check.py (venue eswa, with the submission package) all checks passed.

# Algorithm layout (2026-12-16)

- Request of the authors: vertical lines for the loops of the pseudocode. Asked afterwards, they chose to keep the
  lines on every block rather than on the loops alone.
- main.tex loads algpseudocodex instead of algpseudocode, with noEnd=false, indLines=true, spaceRequire=false,
  italicComments=false and commentColor=black, and draws the lines at 0.4 pt in 70 % black. The source of Algorithm 1 is
  unchanged. A line runs from below the opening statement of a block to just above its end statement, under the first
  letter of the opening keyword: the function DECIDE, the loops over omega, while, i, b and u, and the conditions of
  lines 12, 41 and 43 (the condition of line 2 has its body on the same line and needs none). The lines are placed with
  TikZ marks, so they stay continuous next to the taller lines 29 and 36.
- Checks: latexmk 40 pages without overfull, underfull or undefined warnings, float map unchanged, check.py (venue eswa,
  with the submission package) all checks passed. A clean build with pdflatex, bibtex, pdflatex and pdflatex, the
  sequence of journal systems, gives the same pages as latexmk.

# Section 5.9 as one paragraph (2026-12-16)

- Request of the authors: restructure the content of Section 5.9 (Managerial insights) as one paragraph.
- The five numbered items become one paragraph whose sentence order carries the structure: load and order selection, the
  share of the gain available without training and the untrained version as a starting point, the simulation budget and
  the time per decision, the choice of a fallback by due dates, and demand departing from the prior. Claims and numbers
  (macros) are unchanged; the opening sentence still names Sections 5.2 to 5.8 as the source.
- Checks: latexmk 40 pages without overfull, underfull or undefined warnings, float map unchanged, check.py (venue eswa,
  with the submission package) all checks passed.
