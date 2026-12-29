# Outline

status: confirmed (2026-12-09: outline v0.3, by the authors' approval of the round-9 restructuring plan); earlier: confirmed (2026-12-03, by the corresponding author: outline v0.2 in docs/paper-writing/title-abstract-outline.md, with the pending experiment subsections removed; revised 2026-12-05 at the author's request: no supplementary material, no page limit, appendices A to F in the manuscript, one merged algorithm, more method schematics and experiment figures)
template: cas-sc (Elsevier CAS single column), target journal: Computers & Industrial Engineering, double-anonymized review (rounds 9 to 12: Expert Systems with Applications; until round 8: Journal of Manufacturing Systems)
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

Changes of 2026-12-09 (round 9, outline v0.3, after a simulated ESWA review): the main line is Bayesian paired scenario
simulation with a learned calibration on top. Title "Learning-calibrated Bayesian paired scenario simulation for on-time
order fulfillment in dynamic flexible flow shops". PSL, PPR-AC w/o LC and PPR-AC are three versions of the framework;
superiority claims refer to the 11 external methods. Section 4 is named after the framework and 4.4 after the learned
calibration. Section 5 gains 5.5 Demand departing from the prior (experiment E1) and 5.8 Computation, data and budgets;
5.2 compares with the external methods, 5.3 adds PSL, KOR and the rules on the independent panel (experiment E2), and 5.4
reads the versions and ablations as an evidence ladder, with PSL as a trade-off of simulation budget and the note that
w/o PE also simulates less. "Fulfillment rate" replaces "on-time rate". As built (2026-12-10): Fig. 9 compares the new
layouts with the main panel instances of the same conditions instead of showing the independent panel, which appears in
the four-panel table, in the evidence ladder (Fig. 10 and its table) and in Appendix F.

Changes of 2026-12-16 (round 10): the six method schematics (Figs. 1 to 6) redrawn at the authors' request with a role
palette and drawn glyphs; Fig. 1 is the most pictorial. Captions of Figs. 1, 4, 5 and 6 follow the new drawings.
Sections, data figures and tables unchanged.

Changes of 2026-12-16 (round 11, title and abstract confirmed by the authors): title "Bayesian paired scenario
simulation with learned calibration for on-time order fulfillment in dynamic flexible flow shops", which replaces the
title of round 9 and puts the simulation before the learned calibration. Section 4 carries the new name of the approach,
as do the short title, Section 1, the caption of Fig. 2 and Section 6. The abstract is rebuilt in the order problem,
gap, proposal, mechanism, evidence and implication. Subsections, figures and tables unchanged. The back-matter list
below follows the authors' Overleaf update of this day, which they confirmed: the declaration of competing interest and
the declaration of generative AI and AI-assisted technologies in the writing process are commented out in
sections/07-declarations.tex (see revision/decisions.md).

Changes of 2026-12-22 (round 12, restructuring plan confirmed by the authors): title "Dynamic flexible flow shop scheduling
for on-time order fulfillment by paired simulation of Bayesian demand scenarios"; Section 4 carries the short title. The
version without learned calibration is named PPR. Main text from 15 to 10 figures: the per-instance
comparison merges into Fig. 5, the instance factors become the edges of Fig. 9, the box plots of the decision times are
dropped, and the network, the training pipeline and the training curves move to Appendix C. Section 2.3 gains one paragraph
on common random numbers.
Algorithm 1 is limited to the decision procedure, and the training loop moves to Appendix C.

Changes of 2026-12-29 (round 13, target journal Computers & Industrial Engineering, the authors' decision): double-anonymized
manuscript with a separate title page, references in APA style, highlights as a file of their own. Title, abstract,
sections, figures and tables unchanged.

Changes of 2026-12-29 (round 14, title confirmed by the authors): title "Learning-calibrated Bayesian counterfactual
simulation for dynamic flexible flow shop scheduling"; Section 4 carries the short title, 4.3 is named Counterfactual
simulation of candidate assignments and defines the term, and Appendix B is named Properties of the counterfactual
simulation. Section 2.3 gains one paragraph on counterfactual outcomes. Figures, tables and numbers unchanged.

## Sections
1. Introduction
2. Literature review
   2.1 Dynamic scheduling of flexible flow shops with due dates
   2.2 Deep reinforcement learning for production scheduling
   2.3 Scenario-based lookahead and its combination with learning
3. Problem formulation
   3.1 Problem description
   3.2 Mathematical model
4. Learning-calibrated Bayesian counterfactual simulation
   4.1 Decision process
   4.2 Posterior model of the order stream
   4.3 Counterfactual simulation of candidate assignments
   4.4 Learned calibration with an actor--critic
   4.5 Training method
5. Computational experiments
   5.1 Experimental setup
   5.2 Comparison with external methods
   5.3 Generalization
   5.4 Versions and ablations
   5.5 Demand departing from the prior
   5.6 Effects of instance factors
   5.7 Training dynamics
   5.8 Computation, data and budgets
   5.9 Managerial insights
6. Conclusions

## Appendix
A. Notation
B. Properties of the counterfactual simulation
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
- Data availability
- Acknowledgments

The anonymized version prints only the data availability, without the address of the repository. The title page carries that
address, the CRediT roles, the declaration of competing interest and the acknowledgments.

Commented out by the authors on 2026-12-16, with the text kept in submission.yaml: the declaration of competing
interest, and the declaration of generative AI and AI-assisted technologies in the writing process.

## Figures, tables and algorithms
- Schematics (TikZ, role palette, icons with drawn glyphs; Fig. 1 the most pictorial): Fig. 1 problem illustration, Fig. 2
  framework, Fig. 3 posterior and scenario groups, Fig. 4 counterfactual simulation and branch merging
- Data figures (matplotlib): Fig. 5 paired differences, mean and every instance, Fig. 6 generalization to new layouts and the
  gap to the optimum, Fig. 7 decomposition of the advantage, Fig. 8 prior departures, Fig. 9 results by condition with
  marginal means, Fig. 10 computational efficiency
- Main text: Table 1 positioning, Table 2 instances, Table 3 compared methods, Table 4 main panel, Table 5 all panels, Table 6
  decomposition, Table 7 versions and ablations, Table 8 prior departures, Table 9 data, budgets and decision time
- Main text: Algorithm 1 decision procedure of PPR-AC
- Appendices: Table A.1 notation, Table C.1 features, Table C.2 hyperparameters, Fig. C.1 network, Fig. C.2 training pipeline,
  Fig. C.3 training dynamics, Algorithm C.1 training procedure, Table E.1 baseline settings, Table E.2 training cost, Tables F.1
  to F.5 paired statistics
