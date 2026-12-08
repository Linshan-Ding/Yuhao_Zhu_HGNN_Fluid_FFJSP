# Outline

status: confirmed (2026-12-03, by the corresponding author: outline v0.2 in docs/paper-writing/title-abstract-outline.md, with the pending experiment subsections removed; revised 2026-12-05 at the author's request: no supplementary material, no page limit, appendices A to F in the manuscript, one merged algorithm, more method schematics and experiment figures)
template: cas-sc (Elsevier CAS single column), target journal: Journal of Manufacturing Systems
reference manuscript: v1 of this paper (repository Yuhao_Zhu_FFJSP_Order_GNN_Fluid_model, commit 2efd274): class files, author block, back matter

Changes against v0.2 (see revision/decisions.md):
the separately compiled supplement is dissolved, and its content moves to the appendices A to F of the manuscript;
Section 3 gains a problem illustration; Algorithms 1 and 2 merge into one algorithm, "Training procedure of PPR-AC";
4.4 is named after the actor-critic; 5.3 is named Generalization and covers the longer streams, the new layouts and the
small instances with their full-information optimum; 5.6 Training dynamics reports the training curves and the relation
between training fit and test performance.

Changes of 2026-12-05 (round 6, see revision/decisions.md): the title names the main line, posterior paired scenario
evaluation with learned calibration. The variant PPR-AC w/o LC (the untrained rule of Proposition B.2) and the
independent panel of 90 new instances enter 5.1, 5.3, 5.4, 5.7, 5.8, the conclusions and Appendices B, C, D and F;
5.4 gains Fig. ablation (Fig. 10), so the figures after it are numbered one higher; Table F.1 is split into F.1 and F.2.

Changes of 2026-12-05 (round 7): title "Deep reinforcement learning grounded in Bayesian scenario simulation for on-time
order fulfillment in dynamic flexible flow shops"; abstract, highlights and keywords reframed around a DRL scheduler
grounded in Bayesian scenario simulation; one framing sentence each in the introduction, contribution 2 and the
conclusions. Sections, figures and tables unchanged.

Changes of 2026-12-08 (round 8): Fig. 2 (framework) redrawn in illustrated mode with three zones, numbered steps 1 to 6
and drawn glyphs; its caption names the steps. Sections, other figures and tables unchanged.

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
   5.6 Training dynamics
   5.7 Computational efficiency
   5.8 Managerial insights
6. Conclusions

## Appendix
A. Notation
B. Properties of the paired evaluation
C. Implementation details
   C.1 Features and network
   C.2 Continuation policy and price profiles
   C.3 Reference planner
   C.4 Scenarios and training losses
   C.5 Computing environment and timing
D. Instances, priors and offline model
   D.1 Instance generation and prior fitting
   D.2 Exact offline model
   D.3 Data separation and development history
E. Baseline specifications and training cost
F. Paired statistics on all panels

## Back matter
- CRediT authorship contribution statement
- Declaration of competing interest
- Data availability
- Acknowledgments
- Declaration of generative AI and AI-assisted technologies in the writing process

## Figures, tables and algorithms
- Schematics (TikZ, icon mode; Fig. 2 in illustrated mode): Fig. 1 problem illustration, Fig. 2 framework, Fig. 3
  posterior and scenario groups, Fig. 4 paired evaluation and branch merging, Fig. 5 actor-critic architecture,
  Fig. 6 training pipeline
- Data figures (matplotlib): Fig. 7 paired differences and win/tie/loss counts, Fig. 8 per-instance comparison,
  Fig. 9 generalization to new layouts and the gap to the optimum, Fig. 10 ablation on all panels, Fig. 11 effects of
  instance factors, Fig. 12 results by condition, Fig. 13 training dynamics, Fig. 14 decision time and its scaling
- Main text: Table 1 positioning, Table 2 training instance, test panels and independent panel, Table 3 compared
  methods, Table 4 main panel, Table 5 four panels with the gap to the optimum, Table 6 ablation
- Main text: Algorithm 1 training procedure of PPR-AC (with the decision function)
- Appendices: Table A.1 notation, Table C.1 features, Table C.2 hyperparameters, Table E.1 baseline settings, Table E.2
  training cost, Tables F.1 and F.2 paired effects with Wilcoxon and sign tests
