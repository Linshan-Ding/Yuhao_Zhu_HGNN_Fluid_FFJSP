# Literature search for the cover letter (2026-12-11)

The authors asked that the cover letter cite only papers of the target journal, Expert Systems with Applications
(ESWA). This search supplies the journal-fit paragraph of the letter (`submission.yaml`, `cover_letter.fit`, in the
manuscript repository) and nothing else: the citations of the manuscript are unchanged. Every paper screened in
detail is a row of [`sota-table.csv`](sota-table.csv), the four cited ones first.

All records come from live queries on 2026-12-11, none from memory. Repeat queries 1 to 3 shortly before submission
to catch papers published since.

## Scope

- Journal: ESWA, OpenAlex source S13144211 (ISSN 0957-4174), works of type article.
- Years: OpenAlex publication years 2024 to 2026, that is the year of online publication. Citations use the year of
  the volume from Crossref (published-print), which can be one year later.
- Sources: OpenAlex for search and filters, Crossref for bibliographic records, OpenAIRE for abstracts, web search
  restricted to sciencedirect.com for abstracts as quoted in the results, and open full texts in institutional
  repositories. ScienceDirect and SSRN refuse automated access, so a full text was read only where an open
  repository copy exists.

## Queries

Counts are those of the OpenAlex works API with `search=<query>` and the filter
`primary_location.source.id:S13144211,publication_year:2024-2026,type:article`, rerun on 2026-12-11 for this record.

| # | Query | Hits | Purpose |
|---|---|---|---|
| 1 | deep reinforcement learning dynamic flexible job shop scheduling | 21 | learning schedulers for dynamic flexible job shops |
| 2 | deep reinforcement learning dynamic hybrid flow shop scheduling | 16 | the same for hybrid flow shops |
| 3 | ("Monte Carlo tree search" OR lookahead OR rollout OR "approximate dynamic programming") AND scheduling | 26 | lookahead and simulation-based scheduling |
| 4 | rollout scheduling | 11 | the same, narrower |
| 5 | eight queries pooled, first 50 hits of each (see below) | 91 unique | sweep of learning-based dynamic scheduling |
| 6 | filter `title.search:reinforcement learning scheduling` and `is_oa:true` | 10 | readable full texts |
| 7 | filter `locations.source.id:S4306400194` (a copy on arXiv), search "scheduling" | 140 | readable full texts |
| 8 | arXiv API, journal reference "Expert Systems with Applications" with scheduling terms | none usable | readable full texts |
| 9 | web search restricted to sciencedirect.com, one query per candidate title | – | abstracts of candidates without an open record |

Query 5 pooled: deep reinforcement learning dynamic job shop scheduling (26 hits); reinforcement learning dynamic flow
shop scheduling (20); reinforcement learning job arrivals scheduling (12); reinforcement learning new job insertion
scheduling (6); proximal policy optimization dynamic scheduling (24); graph neural network reinforcement learning
dynamic scheduling (64, of which the first 50 were taken); reinforcement learning order due date tardiness dynamic
scheduling (2); multi-agent reinforcement learning dynamic scheduling manufacturing (30).

## Screening

1. Titles of all hits. Kept: dynamic or stochastic scheduling in manufacturing or intralogistics with a learning or
   lookahead method. Dropped: other problems (routing, energy systems, medicine, language models and others) and
   learning-based scheduling of static problems, that is with no dynamic event or uncertainty in the title. The 19
   works kept are the rows of `sota-table.csv`.
2. Abstracts where obtainable (OpenAIRE, abstracts quoted in search results) and the full text where an open copy
   exists (Battistotti et al., 2025, open access, copy in the IRIS repository of Politecnico di Torino).
3. Selection for the letter. Inclusion: (i) an ESWA volume of 2025 or 2026; (ii) dynamic scheduling with random
   arrivals of orders or jobs, or a lookahead method for scheduling under uncertainty; (iii) what the letter says
   about the paper is confirmed by its abstract or full text; (iv) three to five papers in all, those closest to the
   setting of the manuscript first. Outcome: three deep reinforcement learning schedulers (Zhang et al., 2026;
   Liu et al., 2026; Xu et al., 2026) for the first sentence of the fit paragraph and one lookahead study
   (Battistotti et al., 2025) for the second. Within query 3, no other ESWA paper of 2024 to 2026 compares rollout
   and Monte Carlo tree search for a scheduling decision under uncertainty.
4. Stop: the last two rounds (queries 6 and 7) added no candidate that met the criteria.

The reason for each paper that was screened but not cited is in the note column of `sota-table.csv`.

## Verification of the cited papers

- The Crossref record of each DOI: title, authors, volume, article number and year of the volume. The four refs.bib
  entries were written from these records, and a field-by-field comparison on 2026-12-11 found no difference.
- OpenAlex reference resolution: four exact matches, none retracted, no Crossref update notice.
- What the letter says about each paper was checked against the full text (Battistotti et al.), the full abstract
  (Xu et al., OpenAIRE) or the ScienceDirect abstract as quoted in search results (Zhang et al., Liu et al.). The full
  texts of Zhang et al., Liu et al. and Xu et al. were not read.
- The first sentence of the fit paragraph says "Several recent deep reinforcement learning schedulers". The search
  found ESWA methods that combine learning with search or simulation (Zhang J. et al., 2026, with Monte Carlo tree
  search; Xie, Li & Li, 2025, with simulation and optimization), so the sentence describes the cited schedulers, not
  every learning scheduler of the journal.

## For the authors

- Xie, Li & Li (2025, ESWA 279, 127488) integrate simulation, optimization and reinforcement learning into a
  closed-loop policy for stochastic scheduling. Its abstract was not readable during selection, so the letter does
  not cite it. Read it before submission. A reviewer may ask how paired posterior simulation with a learned
  calibration differs from it, and Section 2 may need to cite it.
- Zhang J. et al. (2026, ESWA 299, 130243) combine a double DQN with Monte Carlo tree search, a second
  learning-plus-search hybrid for Section 2.
- The manuscript does not cite the four papers of the letter. If it should, they belong in Section 2 and Table 1.

# Second search for the cover letter: Computers & Industrial Engineering (2026-12-29)

The authors changed the target journal to Computers & Industrial Engineering (C&IE) on 2026-12-29. The letter cites
only papers of the target journal, so this search replaces the one above for the journal-fit paragraph
(`submission.yaml`, `cover_letter.fit`). The four ESWA papers were cited in the letter until this day and have left
`refs.bib`. The papers screened for C&IE are the last 15 rows of [`sota-table.csv`](sota-table.csv), the six cited ones
first.

All records come from live queries on 2026-12-29, none from memory. Repeat queries 1 to 4 shortly before submission.

## Scope

- Journal: C&IE, OpenAlex source S196821226 (ISSN 0360-8352).
- Years: from 2019. Citations use the year of the volume from Crossref (published-print).
- Sources: OpenAlex for search, Crossref and OpenAlex for bibliographic records, web search for the abstracts as quoted
  on sciencedirect.com and ssrn.com. ScienceDirect and SSRN refuse automated access, so no full text was read.

## Queries

Each of the queries 1 to 4 is a set of search strings run as one pooled OpenAlex search in titles, abstracts and keywords.
The count is the number of different works returned.

| # | Search strings (pooled) | Years | Works |
|---|---|---|---|
| 1 | dynamic (flexible) job shop with reinforcement learning, deep Q-network or proximal policy optimization; hybrid, flexible or other flow shop with reinforcement learning; scheduling with new jobs or random arrivals, online or in real time; rollout, look-ahead or Monte Carlo tree search with scheduling or dispatching; approximate dynamic programming, stochastic lookahead or scenarios with scheduling under uncertainty; simulation or digital twin with reinforcement learning or dispatching rules; Bayesian with demand, arrivals or orders; tardiness, on-time or due dates in dynamic shops with learning | 2023 to 2027 | 81 |
| 2 | simulation with rollout or look-ahead for scheduling; Monte Carlo with online or real-time dispatching; common random numbers, ranking and selection, optimal computing budget allocation; anticipatory, proactive or predictive scheduling with future or stochastic arrivals; order acceptance, delivery reliability, on-time delivery or service level with scheduling; stochastic programming with shop scenarios; sample average approximation with scheduling; posterior with learning | 2022 to 2027 | 25 |
| 3 | rollout; Monte Carlo tree search; lookahead with simulation or stochastic; approximate dynamic programming; online scheduling with scenarios; scenario, real-time and job shop; simulation-based dispatching with digital twin or lookahead; order acceptance (each with scheduling) | from 2019 | 21 |
| 4 | tree search with shop scheduling; beam search with reinforcement learning; inference-time search with reinforcement learning; look-ahead with shops or dispatching; simulation with reinforcement learning and rollout; Bayesian with arrivals, demand or uncertainty; future orders with forecast or prediction; stochastic programming with flow shops; due dates and on-time with dynamic scheduling | from 2019 | 8 |
| 5 | web search by title for the abstract of each candidate, restricted to sciencedirect.com and ssrn.com where that gave a result | - | 6 papers |

## Screening

1. Titles of all hits. The 15 works closest to the two statements the paragraph needs were looked up one by one: learning-based
   schedulers for dynamic flow shops and flexible job shops, and methods that use simulation, scenarios or lookahead for a
   scheduling decision. They are the rows of the table. The hits hold further reinforcement learning schedulers for dynamic
   shops, which were not looked up, because three examples suffice for the first sentence.
2. Selection for the letter. First sentence: learning-based schedulers for dynamic hybrid flow shops and flexible job shops
   whose abstract describes a decision taken from the current state (Kim et al., 2025; Yan et al., 2025; Ren et al., 2026,
   which the manuscript cites already). Second sentence: every C&IE paper found that looks ahead before a scheduling
   decision (Li et al., 2021; Lai et al., 2026; Zhang et al., 2026).
3. Queries 2 to 4 returned no C&IE paper that compares the candidate decisions in pairs on shared scenarios or that draws
   scenarios for a scheduling decision from a Bayesian posterior of the demand. The third sentence of the paragraph names
   these two differences and makes no claim of priority.
4. Stop: query 4 added no candidate that query 3 had not returned.

## Verification of the cited papers

- Crossref record of each DOI: title, authors, volume, article number and year of the volume. The entries of `refs.bib`
  were written from these records.
- OpenAlex reference resolution: six exact matches, none retracted, no Crossref update notice.
- What the letter says about Kim et al., Yan et al., Ren et al., Lai et al. and Li et al. follows the abstract quoted in
  search results. The abstract of Zhang et al. was not readable: the statement rests on its title and on the description
  in a paper that cites it (a pre-trained reinforcement learning policy enhanced by Monte Carlo tree search, with early
  stopping and an adjustable simulation budget).

## For the authors

- Read Li et al. (2021), Zhang et al. (2026) and Lai et al. (2026) before submission. They are the papers of the journal
  closest to this study, and a reviewer may ask how paired scenario simulation differs from tree search. Section 2.3 of the
  manuscript does not cite them.

# Third search: the term "counterfactual" (2026-12-29)

The title of round 14 names the method counterfactual simulation. This search grounds the term for Section 2.3 and Section
4.3 of the manuscript, looks for work that already uses it for shop scheduling decisions and supplies six references. The
works read or screened one by one are the last nine rows of [`sota-table.csv`](sota-table.csv), the six cited ones first.

## Queries

Each query is one pooled OpenAlex search without a filter on the journal. The count is the number of different works.

| # | Search strings (pooled) | Field | Works | Titles read |
|---|---|---|---|---|
| 1 | counterfactual with scheduling, dispatching or rescheduling; with flow shop, job shop, manufacturing or production; with rollout, scenario simulation or lookahead | title | 83 | 83 |
| 2 | "counterfactual simulation" with scheduling, dispatching or sequencing, and with shops, manufacturing or production; counterfactual with posterior, scheduling and arrivals or demand; with "common random numbers"; with rollout, scheduling and shops or orders; "counterfactual evaluation" and "counterfactual outcomes" with scheduling or dispatching; "counterfactual reasoning" and "structural causal model" with production or shop scheduling | title and abstract, from 2000 | 291 | first 200 |
| 3 | counterfactual, restricted to the OpenAlex topic Scheduling and Optimization Algorithms (T10551) | title and abstract | 35 | 35 |
| 4 | web search by title for the abstracts of two works without an open record | - | 2 works | one abstract found |

## Outcome

1. None of the titles read, and none of the abstracts shown by query 3, describes the simulation of candidate assignments on
   scenarios drawn from a Bayesian posterior of the demand for an online shop scheduling decision. The manuscript makes no
   claim of priority for the term.
2. In scheduling, the word occurs in three other senses: explanations of solutions (Lerouge et al., 2023; Mehdiyev et al.,
   2024), offline evaluation of dispatch policies on recorded decisions (Abdelbaky et al., 2027) and credit assignment in
   multi-agent reinforcement learning after Foerster et al. (2018). Section 2.3 names all three.
3. The definition follows Pearl (2009): the outcome of a unit under an action is a function of the exogenous variables, and
   outcomes under different actions cannot be observed jointly. The three steps of Buesing et al. (2019) map onto the method:
   inference of the scenario from the observations (posterior of the order stream), intervention (candidate assignment) and
   simulation (closed loop to the end of the scenario).

## Verification of the cited papers

- Crossref record of each DOI and the arXiv record of Buesing et al.; OpenAlex reference resolution: all exact matches, none
  retracted. The venue and the order of the authors of Buesing et al. (ICLR 2019) follow the OpenReview record as indexed by
  Lacuna. The year is that of the volume: Abdelbaky et al. appeared online on 17 October 2026 in a volume dated 2027.
- Read in the original: Pearl (2009, pp. 120-121, author's copy), Buesing et al. (2019, pp. 1-10, arXiv), Foerster et al. (2018,
  pp. 1-5, arXiv). Read as full abstract in OpenAlex: Lerouge et al., Mehdiyev et al., Abdelbaky et al. The publisher's pages
  of the last two answered with errors, so their full texts were not read.

## For the authors

- SSRN preprint 10.2139/ssrn.7583669 (Zhang, Ding, Wang and Zhang, 2026, counterfactual frontier guided rescheduling) is the
  closest work by title. SSRN refuses automated access; only its abstract as quoted in search results was read. It estimates how
  far a disturbance propagates and repairs the affected part of an existing schedule, with paired replay as an offline reference.
  Read the full text in a browser before submission.
- Mehdiyev et al. (2024) and Abdelbaky et al. (2027) are open access. Read them before submission, because the manuscript now
  cites them.
