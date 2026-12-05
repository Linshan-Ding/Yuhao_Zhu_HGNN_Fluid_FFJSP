# Fact list: formal results (source: docs/paired-paper/formal/paper_assets, generator: scripts/make_tables.py)

Every number in the manuscript is a macro written by make_tables.py. The qualitative claims below are guarded by
assertions at the end of that script; the manuscript states nothing qualitative about the results beyond them.

- [A1] PPR-AC has the highest mean on-time rate on each of the four test panels.
- [A2] PPR-AC meets the preregistered criterion (higher mean and more wins than losses) against all 12 external baselines.
- [A3] On the main panel, no instance is lost to a dispatching rule or a DRL scheduler.
- [A4] Every rule and every DRL scheduler has a lower mean on the new layouts than on the main panel, while PPR-AC, PSL and KOR have a higher one.
- [A5] On the small instances, PPR-AC has the smallest mean gap to the proved optimum and the most instances at the optimum.
- [A6] Removing the posterior paired evaluation lowers the mean on the main and layout panels, intervals excluding zero.
- [A7] The interval for removing the disagreement discount includes zero on the main panel.
- [A8] Median decision time below 50 ms and P95 below 0.5 s; PSL is faster.
- [A9] On longer streams the interval against PSL includes zero and wins equal losses.
- [A10] The on-time rate of PPR-AC falls as the load rises.
- [A11] PSL has the higher mean in both main-panel conditions with 96 orders at rho = 1.6.
- [A12] The seed spread of PPR-AC is smaller than that of six of the seven DRL schedulers.
- [A13] The greedy schedule of PPR-AC on the training instance does not change during online training.
- [A14] The lead of PPR-AC over the better of the best rule and the best DRL scheduler (the two methods of Fig. factors) is largest at rho = 1.6.
- [A15] On the main panel the best DRL scheduler has a lower mean than the best dispatching rule.
- [A16] Every method loses with the load and gains with looser due dates; the order count moves PPR-AC less than a quarter as much as load or due date factor.
- [A17] Both lookahead planners have higher main-panel means than every rule and every DRL scheduler.
- [A18] PPO and three further DRL schedulers fit the training instance better than the greedy schedule of PPR-AC over their last 300 training episodes, yet every DRL scheduler trails PPR-AC on the main panel.
- [A19] The best schedule found on the training instance (self-imitation target) improves from the first to the last 300 training episodes.
- [A20] PPR-AC leads the strongest dispatching rule or DRL scheduler in every one of the 18 main-panel conditions.
- [A21] The strongest of these competitors is a DRL scheduler in most conditions with tight due dates and a rule in most conditions with loose due dates.
- [A22] In Fig. training (d) every DRL scheduler has a lower main-panel mean than its fit to the training instance, and PPR-AC and its variants a higher one.
- [A23] The median time per decision of PPR-AC in the test runs grows less than threefold from 24 to 192 orders.
