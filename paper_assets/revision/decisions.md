# Standing decisions of the authors

Read this file before every revision round. One line per decision, dated, in the authors' terms.

- 2026-12-03  No further experiments. The manuscript reports only the formal study in docs/paired-paper/formal (outline v0.2, D6).
- 2026-12-03  Outline v0.2 is approved: method framed as posterior scenario planning plus a learned calibration, PSL kept as a baseline and as the reference planner, no Discussion section, limitations only in the Conclusions, managerial insights close Section 5.
- 2026-12-03  Template: Elsevier CAS single column (cas-sc), target journal Journal of Manufacturing Systems.
- 2026-12-03  Authors and affiliations as on the authors' title page, with Zhiyuan Chen replaced by Wenhan Ba. submission.yaml is the only source of author facts. Wenhan Ba's e-mail, ORCID and biography are still to be supplied by the authors.
- 2026-12-03  Main text at most 20 pages. Material beyond the argument goes to the separately compiled supplementary file (supplementary/supplementary.tex).
- 2026-12-03  The main text discloses selectively to foreground novelty, appeal and effectiveness. Every limitation stays stated factually in the Conclusions, and full tables, training diagnostics and the development history stay in the supplement.
- 2026-12-03  The LaTeX repository holds only the files that compilation needs. Generators, working files and checks stay in paper_assets/ of the code repository.
- 2026-12-03  Literature: no automatic literature search. Citations come only from the existing bibliography until the authors decide on a literature check.
- 2026-12-05  No supplementary material and no page limit (replaces the two supplement decisions of 2026-12-03). Material beyond the argument goes to the appendices A to F of the manuscript, and the main text keeps the training dynamics.
- 2026-12-05  Formal vocabulary of SCI papers throughout. A problem instance is an "instance" (training instance, test instances, generated instances), never a "shop". The physical system stays "the shop".
- 2026-12-05  Abstract in the order of Nature summaries (background, need, gap, "Here we", two method sentences, results, implication). Results as summary claims with at most two anchor numbers that need no explanation: the lead over every rule and DRL scheduler and the median decision time.
- 2026-12-05  One algorithm, "Training procedure of PPR-AC", which contains the decision function DECIDE.
- 2026-12-05  Six method schematics in icon mode (fontawesome5, one icon per entity type) and seven data figures, including the training curves. Every plotted value is exported to paper_assets/figures/data/fig-*.csv.
- 2026-12-05  No new training or evaluation runs. All added figures and numbers are derived from the frozen formal results in docs/paired-paper/formal.
- 2026-12-05  Float placement is tuned only through the order of float sources and the size of figures and tables, never through position specifiers. Float barriers stand before every main-text section, before the appendices and before the references, but not between appendices.
- 2026-12-05  Author list: Sihan Huang replaced by Yuhao Zhu in the same position (School of Mechanical and Electrical Engineering, Guangzhou University; e-mail and ORCID as in the author block of v1 of this paper), so the Beijing Institute of Technology affiliation is dropped. Wenhan Ba's e-mail, ORCID and biography supplied by the authors (graduate student in intelligent manufacturing; otherwise as for Zhiyuan Chen). CRediT roles drafted for all seven authors in submission.yaml (field credit) and printed as "Name: roles." Yuhao Zhu's biography is still to be supplied.
