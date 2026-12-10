# Fact list: results (generator: scripts/make_tables.py)

Sources, all under docs/paired-paper/:

- formal/paper_assets: the formal study (four test panels, training logs, timing on common states).
- fixed-head-ablation: PPR-AC w/o LC on the four panels, and the independent panel with PPR-AC and PPR-AC w/o LC.
- independent-planners: E2, PSL, KOR and the three rules on the independent panel (evaluated after the formal study).
- prior-shift: E1, the prior-departure panel (untrained methods only, registered design in configs/prior_shift.json).
- revision: the evidence ladder, the untrained version against the external methods, the runs of PPR-AC that decide as
  the untrained version and the time per decision in the test runs (derived from the published rows, no new runs).

Every number in the manuscript is a macro written by make_tables.py. The qualitative claims below are guarded by
assertions in that script, each labelled with its claim; the manuscript states nothing qualitative about the results
beyond them. make_tables.py also checks that every formal row recurs unchanged in the later result files, that the
published files match their recorded digests, that E1 and E2 refer to the frozen study, and that the streams of the
independent panel and of E1 are disjoint from those of the formal panels.

Terms: the 11 external methods are the three rules, the seven DRL schedulers and KOR. The versions of the framework are
PSL and PPR-AC w/o LC (fixed rule, no training); the ablations are PPR-AC w/o DD and PPR-AC w/o PE (trained like
PPR-AC). The formal specification registered 12 comparisons, the 11 external methods and PSL.

## Formal study and the untrained version

- [A1] PPR-AC has a higher mean fulfillment rate than every external method on each of the four test panels. Among all methods it is first on the main panel, the new layouts and the small instances; on the longer streams PPR-AC w/o LC is ahead of it by less than 0.05 pp.
- [A2] PPR-AC meets the preregistered criterion (higher mean and more wins than losses) in all 12 registered comparisons, the 11 external methods and PSL.
- [A3] On the main panel, no instance is lost to a dispatching rule or a DRL scheduler.
- [A4] Against the main-panel instances of the same conditions, every rule and every DRL scheduler has a lower mean on the new layouts (by more than 5 pp), PPR-AC, its versions and its ablations a higher one (by more than 2 pp), and KOR an almost equal one (within 0.1 pp).
- [A5] On the small instances, PPR-AC has the smallest mean gap to the proved optimum and the most instances at the optimum.
- [A6] Removing the posterior paired evaluation (PPR-AC w/o PE) lowers the mean on the main and layout panels, intervals excluding zero.
- [A7] The interval for removing the disagreement discount includes zero on the main panel.
- [A8] On the common public states the median decision time of PPR-AC is below 50 ms and its P95 below 0.5 s; PSL is faster.
- [A9] On longer streams the interval of PPR-AC against PSL includes zero and wins equal losses.
- [A10] The fulfillment rate of PPR-AC falls as the load rises.
- [A11] PSL has the higher mean in both main-panel conditions with 96 orders at rho = 1.6.
- [A12] The seed spread of PPR-AC is smaller than that of six of the seven DRL schedulers.
- [A13] The greedy schedule of PPR-AC on the training instance does not change during online training.
- [A14] The lead of PPR-AC over the better of the best rule and the best DRL scheduler (the two methods of Fig. factors) is largest at rho = 1.6.
- [A15] On the main panel the best DRL scheduler has a lower mean than the best dispatching rule.
- [A16] Every method loses with the load and gains with looser due dates; the order count moves PPR-AC less than a quarter as much as load or due date factor.
- [A17] PSL and KOR, the two planners that simulate before they commit, have higher main-panel means than every rule and every DRL scheduler.
- [A18] PPO and three further DRL schedulers fit the training instance better than the greedy schedule of PPR-AC over their last 300 training episodes, yet every DRL scheduler trails PPR-AC on the main panel.
- [A19] The best schedule found on the training instance (self-imitation target) improves from the first to the last 300 training episodes.
- [A20] PPR-AC leads the strongest dispatching rule or DRL scheduler in every one of the 18 main-panel conditions.
- [A21] The strongest of these competitors is a DRL scheduler in most conditions with tight due dates and a rule in most conditions with loose due dates.
- [A22] In Fig. training (d) every DRL scheduler has a lower main-panel mean than its fit to the training instance, and PPR-AC and its two ablations a higher one.
- [A23] The median time per decision of PPR-AC in the test runs grows less than threefold from 24 to 192 orders.
- [A24] The interval for the learned calibration (PPR-AC minus PPR-AC w/o LC) includes zero on the main panel, the independent panel, the longer streams and the new layouts.
- [A25] On the main panel and the new layouts the learned calibration adds less than the posterior paired evaluation, and of the single components only the removal of the posterior paired evaluation has an interval that excludes zero. On the independent panel the gain of the learned calibration is positive and smaller than on the main panel.
- [A26] PPR-AC w/o LC wins more instances than it loses against PPR-AC on the new layouts and has the higher mean on the longer streams. On the small instances PPR-AC is ahead on the two instances of one condition only, by one on-time order with every seed, ties the other six, and the Wilcoxon p-value exceeds 0.05.
- [A27] PPR-AC w/o LC has a higher mean than PSL on the main panel, the longer streams and the new layouts and a lower one on the small instances. On the main panel it is above every external method and below PPR-AC w/o DD. The printed gap of PPR-AC to PSL is exactly the learned calibration plus the gap of PPR-AC w/o LC to PSL, on the main panel and on the new layouts.
- [A28] PPR-AC w/o LC decides faster than PPR-AC on the common states, by less than a tenth of its median time.
- [A29] On the main panel KOR is, of KOR, the two versions and the two ablations, the farthest behind PPR-AC, and PPR-AC loses instances to each of these five (by A3, to no rule and no DRL scheduler).

## Evidence ladder, untrained comparisons and decision time (docs/paired-paper/revision)

- [A30] On each of the five panels the four ladder steps (closed-loop rollout of the arrived orders, posterior future orders simulated in pairs, wider paired query with the fixed rule, learned calibration) add up exactly to the lead of PPR-AC over the strongest rule or DRL scheduler (on the independent panel, the best rule), and the closed-loop rollout is the largest step, more than twice any other.
- [A31] PPR-AC w/o LC is above every rule and every DRL scheduler on each of the four test panels. It is above KOR on the main panel, the longer streams and the new layouts and below it on the small instances; on the independent panel its interval against KOR lies above zero.
- [A32] On the new layouts a decision of PPR-AC in the test runs takes more than 10 s on average, at least five times as long as one of PSL.
- [A33] On the main panel fewer than 15% of the runs of PPR-AC decide exactly as PPR-AC w/o LC.
- [A40] The posterior step excludes zero on the main, independent, longer-stream and layout panels and ties on every small instance. The wider query has an interval above zero on the new layouts and the independent panel only, includes zero on the main panel and the longer streams and is negative on the small instances. The calibration step includes zero on the four larger panels and is positive on the small instances.

## E2: PSL, KOR and the rules on the independent panel (docs/paired-paper/independent-planners)

- [A41] On the independent panel the seven evaluated methods (PPR-AC, PPR-AC w/o LC, PSL, KOR and the three rules) keep the order of their main-panel means.
- [A45] On the independent panel PPR-AC is above PSL, KOR and every rule with intervals that exclude zero (against each rule above 10 pp). On the main panel the interval of PPR-AC against PSL excludes zero, while the unadjusted Wilcoxon test does not reach 0.05.

## E1: demand departing from the prior (docs/paired-paper/prior-shift)

- [A34] Registered primary result: on the 100 pooled departure instances PPR-AC w/o LC meets the registered criterion (higher mean, more wins than losses, 95% interval above zero) against KOR and each of the three rules, 4 of 4 comparisons.
- [A35] PPR-AC w/o LC and PSL are not separated on any tier of E1: the interval includes zero pooled and in every condition, control included.
- [A36] In every one of the five departure conditions the interval of PPR-AC w/o LC against KOR and against each rule lies above zero.
- [A37] Bursty arrivals and the higher load lower every method by more than 5 pp; under the higher load every method is lower on each of the 20 paired instances.
- [A38] The skewed mix raises every rule by more than 2 pp and changes PSL, KOR and PPR-AC w/o LC by less than 1.1 pp, so the lead over the strongest rule is smaller than under control.
- [A39] KOR, which uses no prior, loses at least as much as PPR-AC w/o LC under bursts and under the higher load.
- [A42] The lead of PPR-AC w/o LC over KOR is smallest under the allowance departure and largest under the higher load; the lead over the strongest rule of a condition is smallest under the allowance departure.
- [A43] The tight allowance lowers every method on every paired instance and the loose allowance raises every method on every paired instance. In both blocks the three simulating planners lose more (tight) or gain less (loose) than every rule.
- [A44] On the second machine, PPR-AC w/o LC decides slowest under the allowance departure.
