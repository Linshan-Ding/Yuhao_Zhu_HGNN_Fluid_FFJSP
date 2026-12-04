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
