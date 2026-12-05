# Outline

status: confirmed (2026-12-03, by the corresponding author: outline v0.2 in docs/paper-writing/title-abstract-outline.md, with the pending experiment subsections removed; the author then asked for the full manuscript with selective disclosure and a main text of at most 20 pages)
template: cas-sc (Elsevier CAS single column), target journal: Journal of Manufacturing Systems
reference manuscript: v1 of this paper (repository Yuhao_Zhu_FFJSP_Order_GNN_Fluid_model, commit 2efd274): class files, author block, back matter

Changes against v0.2, made for the page limit and the selective disclosure the author asked for (see revision/decisions.md):
training convergence moves to the supplement (S4); the appendix becomes a separately compiled supplementary file;
the notation table moves to the supplement (S1); no separate problem illustration (Figs. 1 and 2 show a decision epoch);
4.4 is named after the actor-critic; 5.3 is named Generalization and covers the longer streams, the new layouts and the
small shops with their full-information optimum.

## Sections
1. Introduction
2. Literature review
   2.1 Dynamic scheduling of flexible flow shops with due dates
   2.2 Deep reinforcement learning for production scheduling
   2.3 Scenario-based lookahead and its combination with learning
3. Problem formulation
   3.1 Problem description
   3.2 Mathematical model
4. Paired posterior-return actor--critic
   4.1 Decision process
   4.2 Posterior model of the order stream
   4.3 Paired evaluation of candidate assignments
   4.4 Confidence-calibrated actor--critic
   4.5 Training method
5. Computational experiments
   5.1 Experimental setup
   5.2 Comparison with baselines
   5.3 Generalization
   5.4 Ablation study
   5.5 Effects of instance factors
   5.6 Computational efficiency
   5.7 Managerial insights
6. Conclusions

## Supplementary material (separate document, supplementary/supplementary.tex)
S1 Notation
S2 Properties of the paired evaluation
S3 Features, network, hyperparameters and computing environment
S4 Training curves and retained checkpoints
S5 Instance generation, prior fitting and data separation
S6 Baseline specifications and budgets
S7 Supplementary results
S8 Development and selection history

## Back matter
- CRediT authorship contribution statement
- Declaration of competing interest
- Data availability
- Acknowledgments
- Declaration of generative AI and AI-assisted technologies in the writing process

## Figures, tables and algorithms
- Main text: Fig. 1 framework (schematic), Fig. 2 paired evaluation and branch merging (schematic), Fig. 3 transfer to new
  layouts and fulfillment against decision time, Fig. 4 effects of instance factors
- Main text: Table 1 positioning, Table 2 training shop and test panels, Table 3 compared methods, Table 4 main panel,
  Table 5 four panels, Table 6 ablation
- Main text: Algorithm 1 decision at one epoch, Algorithm 2 training with checkpoint selection
- Supplement: Table S1 notation, S2 features, S3 hyperparameters, S4 baseline settings, S5 budgets, S6 paired effects with
  Wilcoxon tests, S7 ranking on all panels, S8 gap to the optimum, S9 conditions, S10 decision times; Fig. S1 training
  curves, Fig. S2 differences to PSL by condition and factor level
