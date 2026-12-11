#!/usr/bin/env python3
"""Prose-style checks for academic text (items 14-27 and 30-33 of the manuscript checkers), standalone.

    python stylecheck.py sections/*.tex                  # LaTeX sections
    python stylecheck.py paper/zh-draft.tex --zh         # Chinese text (auto-detected when >30% CJK)
    python stylecheck.py draft.md notes.txt              # Markdown / plain text (**bold** counts as emphasis;
                                                         # headings are sections, tables and block quotes are not prose)
    python stylecheck.py sections/*.tex --baseline style_baseline.json
    python stylecheck.py sections/*.tex --method-name FeasiSched   # the one CamelCase name that is allowed
    python stylecheck.py response.md --genre rebuttal    # response letters and cover letters (--genre letter)
    python stylecheck.py sections/*.tex --display-style cited      # house style of numbered displays (item 32)
    python stylecheck.py sections/*.tex --outline-dir notes        # write reverse-outline.md there (item 27)

Items
 14. no semicolons survive in the running prose
 15. sentence-initial connectives stay within budget per section
 16. none of the banned stock phrases appears
 17. no defensive writing: hedges within budget per section and never stacked in one sentence,
     every qualifier decidable, no meta-comments, pre-emptive defences, apologies or excuses,
     disclaimers and scope caveats only in the limitations section, "to the best of our
     knowledge" at most once outside the abstract
 18. coined names and self-made acronyms stay within the naming budget
 19. no mid-sentence colon in the running prose
 20. no dash used as a parenthetical in the running prose (a range of numbers or of references,
     20--50 or \\eqref{a}--\\eqref{b}, is not a parenthetical)
 21. no bold or italic emphasis inside a sentence; run-in headings within budget
 22. the abstract is a single paragraph
 23. sentence length varies; triplet lists stay within budget
 24. intensifiers, generic verbs and abstract nouns stay within density limits
 25. every prose paragraph in method/experiment sections carries something concrete
 26. no citation cluster of more than four keys
 27. a reverse outline (first sentence of every paragraph) is written for review (into --outline-dir)
 30. vocabulary register, both ways: obscure words where the field uses a plain one, and colloquial
     words, contractions and ", so" clauses where a paper uses the written form
 31. symbols and hyphens: arrows and operators standing in for words (prose and tables),
     hyphen chains, prefix hyphens the field does not use, CamelCase coined names;
     in Chinese text, ASCII straight quotes and half-width , ; : between Chinese characters
 32. proofs and derivations: no paragraph-style proofs, no inline relation chains,
     multi-line derivations carry step justifications or labels; with --display-style cited,
     a numbered display carries no closing punctuation, follows a sentence that cites its
     number, and is followed by a new sentence
 33. scaffolding: enumeration labels, summary and roadmap paragraphs, parenthetical
     density, "Note that"-style openers (folded into item 15), lists in running text

Items 28-29 belong to the manuscript checker (submission package, anonymity), so the
style items continue at 30. The numbering continues the manuscript checkers' items 1-13 (consistency and venue
limits, in check.py of the opt-paper-manuscript and ml-paper-manuscript skills), which import
run_style_checks from this file. A line that legitimately breaks a rule carries a `% style-exempt`
comment (in Markdown: `<!-- style-exempt -->` on that line). Thresholds come from style_baseline.json when present (style_baseline.py
measures them from published papers in the target venue) and from the built-in
defaults otherwise. Exit code 1 on any FAIL.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


# ---- 14-27, 30-33: prose style ------------------------------------------
# Written drafts, not the revision pass, are where style is won: these checks
# run after every section is drafted, then once more over the whole manuscript.

MARK_MATH, MARK_REF = " \u27e6m\u27e7 ", " \u27e6r\u27e7 "      # what prose_of(marks=True) leaves for inline math and references
MATH_ENVS = r"(?:equation|align|gather|multline|eqnarray|algorithmic|tabular|tabularx|thebibliography|center|titlepage)\*?"
# Macros whose argument is structural text (captions, placeholders, notes), not running prose.
STRUCTURAL_MACROS = {"caption": 1, "figplace": 4, "draftnote": 1, "label": 1, "includegraphics": 1,
                     "input": 1, "bibliography": 1, "texttt": 1, "url": 1,
                     # citations and cross-references: their keys and labels (fig:x, DBLP:conf/...) are not prose
                     "cite": 1, "citep": 1, "citet": 1, "citealp": 1, "citealt": 1, "citeauthor": 1, "citeyear": 1,
                     "citeyearpar": 1, "nocite": 1, "parencite": 1, "textcite": 1, "autocite": 1, "footcite": 1,
                     "ref": 1, "eqref": 1, "autoref": 1, "pageref": 1, "nameref": 1, "subref": 1,
                     "cref": 1, "Cref": 1, "crefrange": 2, "Crefrange": 2}


def strip_macro(t: str, name: str, nargs: int) -> str:
    """Remove \\name{...}{...} with balanced braces, keeping newlines for line numbers."""
    out, i, pat = [], 0, re.compile(r"\\" + name + r"\*?(?:\[[^\]]*\])*\s*\{")      # \citep[see][p.~3]{key}: any number of optional arguments
    while True:
        m = pat.search(t, i)
        if not m:
            out.append(t[i:]); break
        out.append(t[i:m.start()])
        j, removed = m.end() - 1, 0
        while removed < nargs and j < len(t) and t[j] == "{":
            depth, k = 0, j
            while k < len(t):
                depth += t[k] == "{"
                depth -= t[k] == "}"
                k += 1
                if depth == 0:
                    break
            out.append("\n" * t[j:k].count("\n")); j, removed = k, removed + 1
            while j < len(t) and t[j] in " \t":
                j += 1
        out.append(" "); i = j
    return "".join(out)


def prose_of(text: str, marks: bool = False) -> str:
    """Strip everything that legitimately carries semicolons, colons, bold or keywords.

    Multi-line strips keep their newlines so line numbers still match the
    source file (the style-exempt lookup depends on that). With marks=True, inline
    math becomes MARK_MATH and a citation or cross-reference becomes MARK_REF, so a
    check can still see that a sentence points at a number, a formula or a table."""
    keep_lines = lambda m: "\n" * m.group(0).count("\n")
    t = strip_comments(text)
    if "\\begin{document}" in t:                              # single-file sources: drop the preamble
        i = t.index("\\begin{document}")
        t = "\n" * t[:i].count("\n") + t[i:]
    t = re.sub(r"\\(?:re)?newcommand\*?\{[^}]*\}(?:\[\d\])*\{.*?\}\s*$", keep_lines, t, flags=re.M | re.S)
    t = re.sub(r"^.*(?:\\noindent\s*\\textbf\{(?:关键词|Highlights|Keywords)|通讯作者|Corresponding author)[^\n]*$", "", t, flags=re.M)
    t = re.sub(r"^[ \t]*(?:\\textbf\{(?:关键词|Highlights|Keywords|Key words|Index Terms)"
               r"|(?:关键词|Keywords|Key words|Index Terms)[ \t]*[:：])[^\n]*$", "", t, flags=re.M)   # keyword lines without \noindent (Markdown, plain text)
    t = re.sub(r"〔[^〕]*〕|\[FACT NEEDED:[^\]]*\]", " ", t)       # placeholders: template slots, facts the author owes
    t = re.sub(r"\\begin\{(%s)\}.*?\\end\{\1\}" % MATH_ENVS, keep_lines, t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$", keep_lines, t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", (lambda m: MARK_MATH + "\n" * m.group(0).count("\n")) if marks else " ", t)
    t = re.sub(r"\\\[.*?\\\]", keep_lines, t, flags=re.S)
    if marks:
        t = re.sub(r"\\(?:(?:cite|parencite|textcite|autocite|footcite)[a-zA-Z]*|(?:eq|auto|page|name|sub|c|C)?ref)\*?(?:\[[^\]]*\])*\{[^}]*\}",
                   lambda m: MARK_REF + "\n" * m.group(0).count("\n"), t)
    t = re.sub(r"\\hyperref\[[^\]]*\]", " ", t)              # \hyperref[sec:x]{Section 2}: the label goes, the text stays
    for name, n in STRUCTURAL_MACROS.items():
        t = strip_macro(t, name, n)
    t = re.sub(r"\\item\[[^\]]*\]", r"\\item", t)          # list labels such as \item[\textbf{A1}]
    t = re.sub(r"\\(?:section|subsection|subsubsection|paragraph)\*?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:begin|end)\{[^}]*\}", " ", t)
    return t


# ---- word lists: English -------------------------------------------------
CONNECTIVES = ("moreover", "furthermore", "additionally", "in addition", "notably",
               "consequently", "specifically", "overall", "meanwhile", "nevertheless", "thus",
               "note that", "importantly", "interestingly", "crucially", "it is important to note",
               "in particular", "in other words", "that is,", "to this end", "in this way")
BANNED = ("it is worth noting", "plays a crucial role", "plays a pivotal role",
          "delve into", "leverage", "in this section, we will", "aims to")
# 17: defensive writing (style-rules.md section 3). Hedges count against a per-section budget and never stack in
# one sentence; the other kinds are out wherever they occur, except that disclaimers and scope caveats belong in the
# limitations section and "to the best of our knowledge" is allowed once. Regular expressions over lower-cased prose.
HEDGES = (r"\bmay\b", r"\bmight\b", r"\bpossibly\b", r"\bperhaps\b", r"\bpotentially\b", r"\bto (?:some|a certain) (?:extent|degree)\b",
          r"\brelatively\b", r"\barguably\b", r"\bsomewhat\b", r"\bpresumably\b", r"\bconceivably\b", r"\bseemingly\b",
          r"\b(?:appears?|seems?) to\b", r"\bwe (?:believe|feel|hope|suspect|speculate|think)\b")
HEDGE_MODALS = r"\b(?:may|might|could)\b"
HEDGE_SOFTENERS = (r"\b(?:possibly|perhaps|potentially|arguably|somewhat|presumably|conceivably|seemingly|to (?:some|a certain) (?:extent|degree)"
                   r"|(?:appears?|seems?) to|we (?:believe|feel|hope|suspect|speculate|think))\b")
NAMED = r"(?!,? (?:where|when|in which|for which|with|whose|that|of|such as|such that|like)\b)"   # "in cases where ..." names its condition
DEFENSIVE = {
    # undecidable qualifier: fine when the sentence also carries a number, a formula, a reference or an example
    "vague qualifier": (r"\b(?:in|for) (?:some|certain|many|most|specific|particular) (?:cases|settings|scenarios|situations|circumstances|instances)\b" + NAMED,
                        r"\bunder (?:some|certain|specific|particular|mild|suitable|appropriate|reasonable) (?:conditions|circumstances|settings|assumptions)\b" + NAMED,
                        r"\bto a (?:large|great|limited) (?:extent|degree)\b", r"\bin (?:some|a certain) (?:sense|respects?|ways)\b"),
    "meta-comment": (r"\bit (?:should|must|has to|needs to) be (?:noted|emphasi[sz]ed|stressed|pointed out|mentioned|clarified|remembered|recalled)\b",
                     r"\bit is (?:worth|important to) (?:emphasi[sz]ing|mentioning|pointing out|stressing|emphasi[sz]e|stress|mention|point out|clarify)\b",
                     r"\bwe (?:would like to|wish to|want to) (?:stress|emphasi[sz]e|point out|note|clarify|highlight|remind)\b",
                     r"\bwe (?:stress|emphasi[sz]e|caution) (?:that|again)\b", r"\bneedless to say\b", r"\bit goes without saying\b",
                     r"\bit bears (?:repeating|emphasi[sz]ing|mentioning)\b"),
    "pre-emptive defence": (r"\b(?:one|some|readers?|reviewers?|critics?|skeptics?) (?:may|might|could|would) (?:argue|object|wonder|question|ask|think|suspect|contend)\b",
                            r"\bit (?:could|can|may|might) be (?:argued|objected|questioned|claimed) that\b",
                            r"\ba (?:skeptical|sceptical|careful|critical) reader\b", r"\badmittedly\b",
                            r"^(?:of course|granted|to be fair|in fairness),", r"\bwhile (?:it is|this is) true that\b"),
    "disclaimer": (r"\bwe (?:do not|don't|did not|cannot|can't|make no|are not) (?:claim|argue|suggest|intend|guarantee|assert|purport|pretend)",
                   r"\b(?:this|that|it|these results?|our results?|the results?|our findings?) (?:does not|do not|doesn't|don't) (?:mean|suggest|say|indicate) that\b",
                   r"\bthis is not to say\b", r"\b(?:is|are) not (?:intended|meant) (?:to|as)\b", r"\bno claim is made\b",
                   r"\bwe (?:acknowledge|admit|concede) that\b"),
    "scope caveat": (r"\b(?:beyond|outside) the scope of (?:this|the present|our|the current) (?:paper|work|study|article|manuscript)\b",
                     r"\b(?:leave|leaves|left|leaving)\b[^.]{0,60}?\b(?:for|to) future (?:work|research|studies|investigation)\b",
                     r"\bfuture (?:work|research|studies) (?:will|could|may|might|should|can)\b", r"\b(?:is|are) (?:left|reserved) for future\b"),
    "apology or excuse": (r"\b(?:due|owing) to (?:the )?(?:space|page|time|length) (?:limitations?|limits?|constraints?|restrictions?)\b",
                          r"\bunfortunately\b", r"\bregrettably\b", r"\bwe apologi[sz]e\b"),
    "novelty hedge": (r"\bto the best of (?:our|the authors'?) knowledge\b", r"\bas far as we (?:know|are aware)\b"),
}
INTENSIFIERS = ("significantly", "substantially", "remarkably", "effectively", "seamlessly",
                "comprehensively", "robustly", "dramatically", "greatly", "highly")
GENERIC_VERBS = ("facilitate", "enable", "ensure", "enhance", "demonstrate", "exhibit", "achieve", "utilize")
ABSTRACT_NOUNS = ("framework", "paradigm", "mechanism", "scheme", "module", "pipeline", "strategy")
NAME_ADJ = ("efficient", "robust", "novel", "smart", "adaptive", "dynamic", "hierarchical", "intelligent")
SUFFIX = r"(?:aware|driven|guided|enhanced|adaptive|based|oriented)"
COMMON_ACRONYMS = {"PPO", "GNN", "GAT", "GCN", "DRL", "RL", "VRP", "TSP", "JSSP", "FJSP", "CVRP", "MDP",
                   "MLP", "CNN", "RNN", "LSTM", "LLM", "GPU", "CPU", "SOTA", "MIP", "MILP", "CP", "GA",
                   "SA", "PSO", "TS", "LKH", "HV", "IGD", "OOD", "API", "CI", "SGD", "KL", "GAE",
                   "AM", "POMO", "OR", "AI", "ML", "DL", "NN", "FIFO", "SPT", "MWKR", "LoRA",
                   # machine learning: models, training, evaluation
                   "NLP", "CV", "ViT", "BERT", "GPT", "VAE", "GAN", "RAG", "VLM", "LM", "PLM", "MLM", "CLM",
                   "SFT", "RLHF", "DPO", "PEFT", "QA", "VQA", "CoT", "ICL", "KD", "EMA", "MoE", "CLIP",
                   "DDPM", "DDIM", "SAE", "NAS", "HPO", "KG", "GP", "BO", "ASR", "TTS", "OCR", "NER", "MT",
                   "NLL", "MSE", "MAE", "RMSE", "AUC", "ROC", "AUROC", "BLEU", "ROUGE", "FID", "IoU", "ECE",
                   "TPR", "FPR", "FLOPs", "SVM", "PCA", "KNN", "ELBO", "MCMC", "MLE", "MAP", "EM", "ERM",
                   "IRM", "DRO", "PAC", "NTK", "ODE", "SDE", "PDE", "IID", "ReLU", "GELU", "DQN", "SAC",
                   "TD", "MCTS", "DDPG", "TRPO", "MARL", "IRL", "BC", "MPC", "CQL", "IQL"}
SUMMARY_TAIL = r"^(this|the proposed|our)\s+(design|approach|mechanism|strategy|scheme|framework|module)\s+(ensures|guarantees|enables|allows|makes)"
# 30: obscure word -> what the field writes. Any word the venue corpus uses twice is allowed anyway.
OBSCURE = {
    "elucidate": "explain", "delineate": "describe", "epitomize": "typify", "underpin": "support",
    "underpins": "supports", "salient": "main", "myriad": "many", "plethora": "many", "intricate": "complex",
    "nuanced": "(delete or say what differs)", "holistic": "(delete or say what is included)",
    "synergistic": "combined", "synergy": "combined effect", "harness": "use", "harnesses": "uses",
    "bolster": "support", "foster": "encourage", "garner": "gain", "pertinent": "relevant",
    "endeavor": "effort", "ameliorate": "improve", "expedite": "speed up", "necessitate": "require",
    "necessitates": "requires", "encompass": "include", "encompasses": "includes", "albeit": "although",
    "whilst": "while", "hitherto": "so far", "heretofore": "so far", "vis-a-vis": "compared with",
    "vis-\u00e0-vis": "compared with", "in lieu of": "instead of", "paramount": "most important",
    "quintessential": "typical", "multifaceted": "(say which facets)", "meticulously": "carefully",
    "pivotal": "key", "cornerstone": "basis", "landscape": "field", "realm": "field", "tapestry": "(delete)",
    "testament": "evidence", "underscore": "show", "underscores": "shows", "showcase": "show",
    "showcases": "shows", "unravel": "explain", "unveil": "present", "usher": "(delete)",
    "embark": "begin", "pave the way": "enable", "shed light on": "explain", "bridge the gap": "(say what is bridged)",
    "at the forefront": "leading", "cutting-edge": "recent", "groundbreaking": "(delete)",
    "transformative": "(delete)", "commence": "begin", "ascertain": "determine", "exemplify": "show",
    "posit": "propose", "purport": "claim", "substantiate": "support", "corroborate": "confirm",
    "amalgamate": "combine", "juxtapose": "compare", "paradigm shift": "(delete)",
    "an array of": "several", "hinges on": "depends on", "boils down to": "reduces to", "akin to": "similar to",
    "wherein": "where", "whereby": "by which", "thereof": "(rewrite)", "therein": "(rewrite)",
    "hereinafter": "(rewrite)", "aforementioned": "these", "utmost": "(delete)", "intriguing": "(delete)",
    "elegant": "(delete)", "noteworthy": "(delete)", "burgeoning": "growing", "ubiquitous": "common",
    "seminal": "early", "profound": "(delete)", "immense": "large", "vast": "large", "sheer": "(delete)",
}
# 30, the other end of the register: colloquial word or phrase -> the written form. Regular expressions over
# lower-cased prose; a word the venue corpus uses twice is allowed anyway. Domain words that only sound
# informal (crew, shop, people) are not listed: they are terms in scheduling and human-factors papers.
COLLOQUIAL = {
    r"a lot of|lots of|plenty of|tons of": "many / much",
    r"a bit(?! (?:of information|string|vector|mask|flip|rate))": "slightly",          # a bit string is a term
    r"a couple of": "two / a few", r"kinda|sorta": "(delete)", r"pretty much": "largely",
    r"really": "(delete)", r"huge": "large", r"big(?:ger|gest)?(?!-m\b| data\b)": "large", r"tired": "fatigued",   # big-M, big data
    r"get|gets|got|gotten|getting": "obtain / become", r"(?<!internet of )things?": "(name it)", r"stuff": "(name it)",
    r"nowadays": "currently", r"anyway": "(delete)", r"okay": "acceptable", r"nice": "(name the property)",
    r"tough": "difficult", r"cheap(?:er|est)?(?! talk)": "inexpensive / less costly", r"till": "until",
    r"figure(?:s|d)? out|find(?:s)? out|found out": "determine",
    r"come(?:s)? up with|came up with": "devise", r"look(?:s|ed)? (?:at|into)": "examine", r"make(?:s)? sure|made sure": "ensure / verify",
    r"go(?:es)? up|went up": "increase", r"go(?:es)? down|went down": "decrease", r"end(?:s|ed)? up": "result in",
    r"more and more": "increasingly", r"and so on": "(list the items)", r"on top of that": "in addition",
    r"(?:about|around) (?=\d)": "approximately",
}
CONTRACTION = r"\b(?:\w+n't|(?:it|that|there|here|what|let)'s|\w+'(?:re|ve|ll))\b"     # don't, it's, we've: written out in a paper
COLLOQUIAL_OPENERS = ("so,", "so ", "plus,", "plus ")                              # sentence-initial So / Plus
ZH_COLLOQUIAL = ("好多", "一大堆", "搞清", "搞定", "弄清", "差不多", "没法", "说白了", "大白话")
ZH_OBSCURE = ("赋能", "抓手", "底层逻辑", "闭环", "颗粒度", "擘画", "彰显", "凸显", "阐释", "诠释", "赋予",
              "不可或缺", "举足轻重", "行之有效", "有力支撑", "深度融合", "全方位", "多维度", "层层递进",
              "应运而生", "蔚然成风", "纵观", "剖析", "探究")
# 31: hyphen chains the field writes as fixed phrases, and prefix words the field writes solid
HYPHEN_OK = {"state-of-the-art", "end-to-end", "out-of-distribution", "out-of-the-box", "off-the-shelf",
             "one-to-one", "one-to-many", "many-to-one", "many-to-many", "peer-to-peer", "first-in-first-out",
             "first-come-first-served", "learning-to-rank", "learning-to-optimize", "in-the-loop",
             "nearest-neighbor-based", "hard-to-solve", "editor-in-chief", "proof-of-concept", "rule-of-thumb",
             "trade-off", "worst-case", "best-of-n",
             "make-to-order", "make-to-stock", "assemble-to-order", "engineer-to-order"}
PREFIX_SOLID = {"nonlinear", "nonconvex", "nontrivial", "nonnegative", "nonzero", "nonstationary",
                "nondeterministic", "nonuniform", "nonempty", "preprocessing", "preprocess", "subproblem",
                "subproblems", "subset", "subsequence", "subgraph", "suboptimal", "subspace", "subtask", "subtasks",
                "multiobjective", "multiagent", "multimodal", "multistage", "coevolution", "reoptimization",
                "reoptimize", "recompute", "reuse", "semidefinite", "interdependent", "intraday", "postprocessing"}
CAMEL_OK = {"PyTorch", "TensorFlow", "GitHub", "OpenAI", "DeepMind", "LaTeX", "BibTeX", "JavaScript",
            "MATLAB", "LightGBM", "XGBoost", "AdamW", "ResNet", "BatchNorm", "LayerNorm", "OpenReview",
            "ArXiv", "YouTube", "MinMax", "OpenMP", "MuJoCo", "GraphSAGE", "PageRank", "WordNet", "ImageNet",
            "HuggingFace", "LangChain", "NumPy", "SciPy", "TensorBoard", "GloVe", "MoCo", "AlphaFold", "AlphaGo",
            "AlphaZero", "HumanEval", "MobileNet", "EfficientNet", "DenseNet", "AlexNet", "SentencePiece",
            "WordPiece", "ControlNet", "DreamBooth", "PointNet", "DeepWalk", "CodeLlama",
            # hardware, office and simulation products named in experimental setups
            "GeForce", "PowerPoint", "LibreOffice", "GitLab", "CatBoost", "AnyLogic", "FlexSim"}
# 33: scaffolding openers
SUMMARY_OPENERS = ("in summary", "to summarize", "to sum up", "in conclusion", "taken together",
                   "in this section, we have", "we have shown that", "overall, this section", "all in all")
ROADMAP_OPENERS = ("the remainder of this", "the rest of this", "this section is organized", "this paper is organized",
                   "the remainder of the paper", "the rest of the paper")
ZH_SUMMARY_OPENERS = ("综上", "总之", "总而言之", "总的来说", "本节总结")
ZH_ROADMAP_OPENERS = ("本文其余部分", "本节其余部分", "本文的组织", "本文结构安排", "下文安排")

# ---- word lists: Chinese -------------------------------------------------
# "值得注意的是" and "综上所述" are banned outright (item 16), so they do not also count against the budget of item 15
ZH_CONNECTIVES = ("此外", "而且", "另外", "首先", "其次", "最后", "总之", "与此同时")
ZH_BANNED = ("值得注意的是", "综上所述", "旨在", "本文所提出的")
ZH_HEDGES = (r"在?一定程度上", r"某种(?:程度|意义)上", r"或许", r"也许", r"大概(?!率)", r"似乎", r"或多或少",
             r"(?<![尽不])(?<!所有)(?<!一切)(?<!各种)(?<!任何)(?<!全部)(?<!每个)(?<!每种)可能(?![性解值])",   # 尽可能、不可能、所有可能的解 are not hedges
             r"(?:我们|笔者)(?:相信|猜测|推测)")
ZH_DEFENSIVE = {
    "vague qualifier": (r"在?(?:某些|一些|部分|特定|大多数|多数|很多|许多|一定)(?:情况|情形|场景|条件|场合)(?:下|中)",
                        r"在?(?:适当|合适|温和|合理)的?(?:条件|假设)(?:下|中)"),
    "meta-comment": (r"需要(?:指出|说明|强调|注意)的是", r"(?:必须|应当|应该|有必要)(?:指出|强调|说明)", r"值得(?:一提|强调|指出|说明)的是",
                     r"不言而喻", r"毋庸(?:赘言|讳言)"),
    "pre-emptive defence": (r"诚然", r"不可否认", r"固然", r"(?:有人|读者|审稿人|批评者)(?:可能|或许|也许)?会(?:认为|质疑|问|怀疑|担心|指出)",
                            r"(?:可能|或许|也许)有人会", r"^当然[，,]", r"(?<=[，；])当然[，,]"),
    "disclaimer": (r"(?:本文|我们|笔者|本研究)并?(?:不|没有|无意)(?:声称|主张|宣称|保证|试图|意在|打算)",
                   r"(?:这|此|上述结果|该结果|这一结果)并?不(?:意味着|代表|表示|是说)", r"并不是说", r"并非(?:要|意在|声称)",
                   r"(?:我们|本文|笔者)(?:也)?(?:承认|坦承)"),
    "scope caveat": (r"超出(?:了)?本(?:文|研究)(?:的)?(?:研究|讨论)?范围", r"不在本(?:文|研究)(?:的)?(?:研究|讨论)?范围", r"留待(?:今后|未来|后续|以后|将来)",
                     r"有待(?:今后|未来|后续|进一步)(?:的)?(?:研究|工作|探索)", r"(?:未来|今后|后续)(?:的)?工作(?:中)?(?:将|可以|会|可|拟)"),
    "apology or excuse": (r"(?:限于|受限于|囿于)(?:篇幅|精力)", r"(?:限于|受限于|囿于|由于|鉴于)时间(?:所限|有限|关系)",
                          r"(?:由于|鉴于)(?:篇幅|精力)(?:所限|有限|限制|关系)", r"遗憾的是", r"不幸的是"),
    "novelty hedge": (r"据(?:我们|笔者|作者)所知", r"就(?:我们|笔者)所知"),
}
DEFENSIVE_ADVICE = {
    "vague qualifier": "with no number, formula, reference or example in the sentence -- name the condition or leave [FACT NEEDED]",
    "meta-comment": "-- state the point itself",
    "pre-emptive defence": "-- give the evidence directly; a real weakness goes to the limitations section",
    "disclaimer": "outside the limitations section -- state the boundary there as a checkable condition, or delete it",
    "scope caveat": "outside the limitations section -- collect boundaries and future work in one place",
    "apology or excuse": "-- drop the excuse, keep the pointer",
    "novelty hedge": "-- keep it once, next to the priority claim it qualifies",
}
# where disclaimers and scope caveats belong: a section, subsection or \paragraph{} run-in heading with such a title
# (or a file named that way); the abstract is where a novelty hedge may repeat the one in the body
LIMIT_TITLE = re.compile(r"limit|conclu|discuss|future|threat|outlook|scope|局限|不足|结论|讨论|展望|未来|研究边界|适用范围", re.I)
ABSTRACT_TITLE = re.compile(r"abstract|摘\s*要", re.I)
# what makes a qualifier decidable: a number, inline math, a citation or cross-reference, an appendix, an example
ANCHOR = re.compile("\\d|\u27e6[mr]\u27e7|\\bappendix\\b|\\btable [ivxl]+\\b|\\be\\.g\\.|\\bfor example\\b|\\bsuch as\\b|附录|例如|比如", re.I)
ZH_INTENSIFIERS = ("显著地", "有效地", "极大地", "大幅", "充分地", "全面地")
ZH_GENERIC_VERBS = ("实现了", "有助于", "促进了", "提升了")
ZH_ABSTRACT_NOUNS = ("框架", "范式", "策略", "模块", "体系")
ZH_SUMMARY_TAIL = r"^(这一|该|上述)(设计|机制|做法|策略)(保证|确保|使得)"

# ---- thresholds: built-in defaults, overridden by style_baseline.json ---
TH_DEFAULT = dict(connectives=2, hedges=2, triplets=2, paragraph_leads=4, sent_cv_min=0.35,
                  intensifier_per_k=3.0, generic_verb_per_k=6.0, abstract_noun_per_k=8.0,
                  cluster=4, acronym_min_uses=10, self_acronyms=1,
                  obscure=2, colloquial=2, so_clause_per_k=3.0, hyphen_per_k=25.0, paren_per_100=1.5, ie_eg=4,
                  enum_groups=1, lists=1, proof_words=120, camel_names=1)


def load_thresholds(baseline, notes: list[str]) -> dict:
    """Built-in defaults, loosened/tightened by style_baseline.json (made by style_baseline.py)."""
    TH = dict(TH_DEFAULT)
    if baseline is not None and Path(baseline).exists():
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        for k in ("intensifier_per_k", "generic_verb_per_k", "abstract_noun_per_k", "connectives"):
            if k in base:
                TH[k] = round(base[k] * 1.2, 2)
        TH["connectives"] = max(1.0, TH["connectives"])           # the rule allows one or two per section: never below 1
        if "sent_cv" in base:
            TH["sent_cv_min"] = round(base["sent_cv"] * 0.8, 2)
        TH["_vocab"] = set(base.get("vocabulary", []))          # words the venue itself uses: item 30 lets them pass
        TH["_hyphenated"] = set(base.get("hyphenated", []))     # hyphen spellings the venue uses: item 31 lets them pass
        notes.append(f"baseline: {Path(baseline).name} (published-paper thresholds, +/-20%)")
    TH.setdefault("_vocab", set()); TH.setdefault("_hyphenated", set())
    return TH


def plain_to_texish(text: str) -> str:
    """Markdown / plain text -> the subset of LaTeX the checks understand. The line count is kept.

    Not prose, dropped: fenced code, YAML front matter, HTML comments, thematic breaks, and
    block quotes (quoted material: other people's words, reviewer comments, status lines).
    Mapped: headings -> \\section{} / \\subsection{} (the section level is the shallowest
    heading level used at least twice; a single title above it is dropped), pipe tables ->
    a tabular block (cells are not prose; arrow glyphs in them are still reported),
    inline code -> \\texttt{}, [text](url) -> text, **bold** -> \\textbf{}, *italic* -> \\emph{}.
    A literal % is escaped so that it does not start a LaTeX comment; a line carrying
    <!-- style-exempt --> ends up with a trailing "% style-exempt"."""
    keep_lines = lambda m: "\n" * m.group(0).count("\n")
    t = re.sub(r"`{3}.*?`{3}", keep_lines, text, flags=re.S)        # fenced code (written without literal triple backticks so the file embeds in Markdown)
    t = re.sub(r"\A---[ \t]*\n.*?\n(?:---|\.\.\.)[ \t]*(?=\n|\Z)", keep_lines, t, count=1, flags=re.S)   # YAML front matter
    t = re.sub(r"<!--.*?-->", lambda m: ("\x00" if "style-exempt" in m.group(0) else "") + keep_lines(m), t, flags=re.S)
    t = re.sub(r"`([^`\n]+)`", lambda m: "\\texttt{" + re.sub(r"[{}$%\\]", " ", m.group(1)) + "}", t)   # inline code
    t = re.sub(r"(?<!\\)%(?!\s*style-exempt)", r"\\%", t)
    levels = [len(m.group(1)) for m in re.finditer(r"^(#{1,6})[ \t]+\S", t, flags=re.M)]
    sec = min((n for n in set(levels) if levels.count(n) >= 2), default=min(levels, default=1))
    lines = t.split("\n")
    is_row = [bool(re.match(r"\s*\|.*\|\s*$", ln)) for ln in lines]
    for i, ln in enumerate(lines):
        exempt = "\x00" in ln
        ln = ln.replace("\x00", "")
        h = re.match(r"(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$", ln)
        if h:
            title, lvl = re.sub(r"\\texttt|[`*{}\\$%]", "", h.group(2)).strip(), len(h.group(1))
            ln = "" if lvl < sec else ("\\section{%s}" if lvl == sec else "\\subsection{%s}") % title
        elif re.match(r"\s*>", ln) or re.match(r"\s*([-*_=])(?:[ \t]*\1){2,}[ \t]*$", ln):
            ln = ""                                                 # block quote, thematic break, setext underline
        elif is_row[i]:
            if i == 0 or not is_row[i - 1]:
                ln = "\\begin{tabular}{l} " + ln
            if i + 1 == len(lines) or not is_row[i + 1]:
                ln = ln + " \\end{tabular}"
        lines[i] = ln + (" % style-exempt" if exempt else "")
    t = "\n".join(lines)
    t = re.sub(r"!\[[^\]\n]*\]\([^)\n]*\)", " ", t)                  # images
    t = re.sub(r"\[([^\]\n]+)\]\([^)\s]*\)", r"\1", t)              # links keep their text
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<![*\w])\*(?!\*)([^*\n]+?)\*(?![*\w])", r"\\emph{\1}", t)
    return t


def run_style_checks(sources, style_sources=None, zh: bool = False, baseline=None, root=None,
                     abstract_text=None, method_name: str | None = None, genre: str = "paper",
                     display_style: str = "sentence"):
    """Items 14-27 and 30-33 over `sources` (whole text: acronym budget, abstract) and `style_sources`
    (per-file items; defaults to `sources`). Returns (problems, notes). `root` is where the
    reverse outline is written (None: it is counted, not written). `abstract_text` lets check.py pass
    the abstract it already parsed. `display_style` is sentence (a display is part of its sentence and
    punctuated with it, the default) or cited (the house style of the manuscript skills: a numbered
    display carries no closing punctuation, the sentence before it cites its number, and the text
    after it starts a new sentence).
    `genre` is paper, rebuttal or letter: in a response letter or a cover letter the concessions,
    clarifications and courtesy phrases of item 17 are reported as notes, and scope statements are
    not checked (answering a reviewer about scope is what such a letter is for)."""
    ZH = zh
    SOURCES = [Path(s) for s in sources]
    STYLE_SOURCES = [Path(s) for s in style_sources] if style_sources is not None else SOURCES
    ROOT = Path(root) if root is not None else None
    problems: list[str] = []
    notes: list[str] = []
    TH = load_thresholds(baseline, notes)
    outline: list[str] = []
    novelty_hits: list[str] = []

    def read_src(p: Path) -> str:
        t = p.read_text(encoding="utf-8")
        return plain_to_texish(t) if p.suffix.lower() in {".md", ".txt"} else t


    def sentences_of(text: str) -> list[str]:
        parts = re.split(r"(?<=[。！？])" if ZH else r"(?<=[.!?])\s+", text)
        return [s.strip() for s in parts if len(re.findall(r"\w", s)) >= (6 if ZH else 3)]


    def length_of(sentence: str) -> int:
        return len(re.findall(r"[\u4e00-\u9fff]", sentence)) if ZH else len(sentence.split())


    def per_k(count: int, total: int) -> float:
        return 1000.0 * count / max(total, 1)


    def sentence_spans(text: str) -> list[tuple[int, int, str]]:
        """(first line, last line, sentence) for every sentence of `text`, line numbers 1-based."""
        out, start = [], 0
        for m in list(re.finditer(r"(?<=[。！？])" if ZH else r"(?<=[.!?])\s+", text)) + [None]:
            end = m.start() if m else len(text)
            seg = text[start:end]
            lead = len(seg) - len(seg.lstrip())
            if len(re.findall(r"\w", seg)) >= (6 if ZH else 3):
                a = text.count("\n", 0, start + lead) + 1
                out.append((a, a + seg.strip().count("\n"), " ".join(seg.split())))
            start = m.end() if m else len(text)
        return out


    def heading_regions(src_text: str, title: re.Pattern, env: str | None = None) -> set[int]:
        """Line numbers under a heading whose title matches `title` -- a section or subsection runs to the next
        heading at its level or above, a \\paragraph{} run-in heading to the next blank line -- and, with `env`,
        the lines of every \\begin{env} ... \\end{env}."""
        out, active, depth = set(), {}, 0
        for i, ln in enumerate(strip_comments(src_text).split("\n"), 1):
            m = re.search(r"\\(section|subsection|subsubsection|paragraph)\*?\{([^}]*)\}", ln)
            if m:
                k = ("section", "subsection", "subsubsection", "paragraph").index(m.group(1))
                active = {lv: hit for lv, hit in active.items() if lv < k}
                active[k] = bool(title.search(m.group(2)))
            elif not ln.strip():
                active.pop(3, None)
            depth += ln.count("\\begin{%s}" % env) if env else 0
            if depth or any(active.values()):
                out.add(i)
            depth = max(0, depth - ln.count("\\end{%s}" % env)) if env else 0
        return out


    for src in STYLE_SOURCES:
        raw = read_src(src)
        raw_lines = raw.splitlines()
        prose = prose_of(raw)
        name = src.name
        low = prose.lower()
        sentences = sentences_of(prose)
        n_units = sum(length_of(s) for s in sentences)          # words (en) or characters (zh)

        # 14: prose semicolons (a "% style-exempt" comment on the line excuses it)
        semi = "；" if ZH else ";"
        for i, line in enumerate(prose.splitlines(), 1):
            if semi in line:
                orig = raw_lines[i - 1] if i <= len(raw_lines) else ""
                if "style-exempt" not in orig:
                    problems.append(f"prose semicolon at {name}:{i}")

        # 15: sentence-initial connectives
        conns = ZH_CONNECTIVES if ZH else CONNECTIVES
        hits = [s[:40] for s in sentences if s.lower().startswith(conns)]
        if len(hits) > TH["connectives"]:
            problems.append(f"{name}: {len(hits)} sentence-initial connectives "
                            f"(budget {TH['connectives']}): {hits[:3]}")

        # 16: banned stock phrases
        for phrase in (ZH_BANNED if ZH else BANNED):
            if phrase in low:
                problems.append(f"{name}: banned phrase '{phrase}'")

        # 17: defensive writing -- hedges within budget per section and never stacked in one sentence; every
        # qualifier decidable; no meta-comments, pre-emptive defences or excuses; disclaimers and scope caveats only
        # in the limitations section; "to the best of our knowledge" once outside the abstract (counted after the loop)
        marked = prose_of(raw, marks=True)
        mlines = marked.split("\n")
        hedge_re = "|".join(ZH_HEDGES if ZH else HEDGES)
        heads = [(0, "")] + [(i, m.group(1).strip()) for i, ln in enumerate(strip_comments(raw).split("\n"))
                             for m in [re.search(r"\\section\*?\{([^}]*)\}", ln)] if m]
        for k, (i0, title) in enumerate(heads):
            i1 = heads[k + 1][0] if k + 1 < len(heads) else len(mlines)
            block = [ml for n, ml in enumerate(mlines[i0:i1], i0) if n >= len(raw_lines) or "style-exempt" not in raw_lines[n]]
            n_hedges = len(re.findall(hedge_re, " ".join(" ".join(block).split()).lower()))
            if n_hedges > TH["hedges"]:
                problems.append(f"{name}: {n_hedges} hedges" + (f" in section '{title}'" if title else "") +
                                f" (budget {TH['hedges']}) -- narrow the claim and cite the number instead of softening it")
        everywhere = set(range(1, len(mlines) + 1))
        stem = Path(name).stem
        limits = everywhere if LIMIT_TITLE.search(stem) else heading_regions(raw, LIMIT_TITLE)
        abstract = everywhere if ABSTRACT_TITLE.search(stem) else heading_regions(raw, ABSTRACT_TITLE, "abstract")
        letter = genre in ("rebuttal", "letter")
        for a, b, s_ in sentence_spans(marked):
            if any("style-exempt" in raw_lines[n - 1] for n in range(a, min(b, len(raw_lines)) + 1)):
                continue
            sl = " ".join(s_.replace(MARK_MATH.strip(), " ").replace(MARK_REF.strip(), " ").split()).lower()
            shown = " ".join(s_.replace(MARK_MATH.strip(), "$..$").replace(MARK_REF.strip(), "[..]").split())
            if ZH:
                stacked = len(re.findall(hedge_re, sl)) >= 2
            else:
                stacked = bool(re.search(HEDGE_MODALS, sl) and re.search(HEDGE_SOFTENERS, sl)) or len(re.findall(HEDGE_SOFTENERS, sl)) >= 2
            if stacked:
                problems.append(f"{name}:{a} stacked hedge in: {shown[:40 if ZH else 60]}")
            for kind, pats in (ZH_DEFENSIVE if ZH else DEFENSIVE).items():
                hit = next((m for m in (re.search(p, sl) for p in pats) if m), None)
                if not hit:
                    continue
                phrase = hit.group(0).strip(" ,，")
                what = f"{name}:{a} {kind} '{phrase}' {DEFENSIVE_ADVICE[kind]}"
                if kind == "novelty hedge":
                    if a not in abstract:
                        novelty_hits.append((f"{name}:{a}", phrase))
                elif kind == "vague qualifier":
                    if not ANCHOR.search(s_):
                        problems.append(what)
                elif kind in ("disclaimer", "scope caveat"):
                    if letter:                              # a response letter discusses scope with the reviewer
                        continue
                    if a in limits:
                        notes.append(f"{name}:{a} {kind} '{phrase}' inside the limitations section -- "
                                     f"fine when it names a checkable condition")
                    elif len(heads) > 1:
                        problems.append(what)
                    else:
                        notes.append(what + " (no section headings in this file: it goes to the limitations section)")
                elif letter:
                    notes.append(f"{name}:{a} {kind} '{phrase}' -- a {genre} may keep it as courtesy or concession, once per answer")
                else:
                    problems.append(what)

        # 19: colons inside a sentence (a colon that ends the line introduces a
        # display block, list or algorithm and is fine)
        colon = "：" if ZH else ":"
        for i, line in enumerate(prose.splitlines(), 1):
            if colon in line and "style-exempt" not in (raw_lines[i - 1] if i <= len(raw_lines) else ""):
                stripped = line.rstrip().rstrip("\\").rstrip()
                if stripped.endswith(colon):
                    notes.append(f"{name}:{i} line-final colon (introducing a block) -- allowed")
                elif not re.search(r"https?:|\d:\d", line):
                    problems.append(f"mid-sentence colon at {name}:{i}")

        # 20: dashes used as parentheticals (number ranges such as 20--50 are fine, and so is a range of
        # references: Eqs.~\eqref{a}--\eqref{b} would otherwise read as " -- " once the macros are stripped)
        ref = r"\\(?:eq|auto|page|name|sub|c|C)?ref\*?\{[^}]*\}"
        ranged = re.sub("(" + ref + r")([\s~]*--[\s~]*)(?=" + ref + ")", lambda m: m.group(1) + m.group(2).replace("--", "  "), raw)
        for i, line in enumerate(prose_of(ranged).splitlines(), 1):
            if "style-exempt" in (raw_lines[i - 1] if i <= len(raw_lines) else ""):
                continue
            if ZH and ("——" in line or "—" in line):
                problems.append(f"dash in prose at {name}:{i}")
            if not ZH and (re.search(r"---|—", line) or re.search(r"\s--\s", line)):
                problems.append(f"dash in prose at {name}:{i}")

        # 21: emphasis inside sentences; run-in headings (\paragraph) within budget
        bold_at = [i for i, line in enumerate(prose.splitlines(), 1) if "\\textbf{" in line]
        for i in bold_at:
            if "style-exempt" not in (raw_lines[i - 1] if i <= len(raw_lines) else ""):
                problems.append(f"bold inside running text at {name}:{i} "
                                f"(use \\paragraph{{}} for a run-in heading, no bold for emphasis)")
        n_emph = len(re.findall(r"\\(?:emph|textit)\{", prose))
        if n_emph > 1:
            problems.append(f"{name}: {n_emph} italic emphases (budget 1: the first definition of a term)")
        for blk in re.split(r"\\section\*?\{", strip_comments(raw)):
            n_leads = len(re.findall(r"\\paragraph\{", blk))
            if n_leads > TH["paragraph_leads"]:
                title = blk.split("}", 1)[0][:20]
                problems.append(f"{name}: {n_leads} run-in headings in section '{title}' (budget {TH['paragraph_leads']})")
        if ZH:
            for i, line in enumerate(strip_comments(raw).splitlines(), 1):
                if re.match(r"\s*\\textbf\{[^}]{1,12}。\}", line):
                    problems.append(f"bold run-in heading at {name}:{i} -- use \\paragraph{{}} instead")

        # 23: sentence rhythm and triplet lists
        lengths = [length_of(s) for s in sentences]
        if len(lengths) >= 8:
            cv = statistics.pstdev(lengths) / max(statistics.mean(lengths), 1)
            if cv < TH["sent_cv_min"]:
                problems.append(f"{name}: sentence lengths too uniform (CV {cv:.2f} < {TH['sent_cv_min']}) "
                                f"-- vary long and short sentences")
            else:
                notes.append(f"{name}: sentence-length CV {cv:.2f}, mean {statistics.mean(lengths):.1f}")
        if not ZH:
            triplets = re.findall(r"\b\w+, \w+,? and \w+\b", prose)
            if len(triplets) > TH["triplets"]:
                problems.append(f"{name}: {len(triplets)} three-item lists (budget {TH['triplets']}): "
                                f"{triplets[:2]}")

        # 24: lexical density (per 1000 words / characters)
        if ZH:
            inten = sum(prose.count(w) for w in ZH_INTENSIFIERS)
            gener = sum(prose.count(w) for w in ZH_GENERIC_VERBS)
            abstr = sum(prose.count(w) for w in ZH_ABSTRACT_NOUNS)
            if prose.count("本文所提出的") > 2:
                problems.append(f"{name}: '本文所提出的' repeated {prose.count('本文所提出的')} times")
        else:
            inten = sum(len(re.findall(r"\b%s\b" % w, low)) for w in INTENSIFIERS)
            gener = sum(len(re.findall(r"\b%s[sd]?\b" % w, low)) for w in GENERIC_VERBS)
            abstr = sum(len(re.findall(r"\b%ss?\b" % w, low)) for w in ABSTRACT_NOUNS)
            extra = len(re.findall(r"not only .{0,60} but also|\brespectively\b", low))
            if extra > 2:
                notes.append(f"{name}: {extra} 'not only/but also' or 'respectively' (limit 2)")
        for label, cnt, key in (("intensifiers", inten, "intensifier_per_k"),
                                ("generic verbs", gener, "generic_verb_per_k"),
                                ("abstract nouns", abstr, "abstract_noun_per_k")):
            rate = per_k(cnt, n_units)
            if rate > TH[key] and cnt >= 3:
                problems.append(f"{name}: {label} at {rate:.1f}/1000 (limit {TH[key]}) -- "
                                f"replace with the specific action or the number")

        # 25: paragraph specificity (method / experiment sections) and summary tails
        lname = name.lower()
        stripped = strip_comments(raw)
        if "\\begin{document}" in stripped:
            stripped = stripped[stripped.index("\\begin{document}"):]
        # which paragraphs belong to a core (method / experiment / problem) section
        core_titles = re.compile(r"方法|实验|问题|模型|method|experiment|result|problem", re.I)
        chunks, section_core = re.split(r"(\\section\*?\{[^}]*\})", stripped), []
        current = not ZH and any(k in lname for k in ("method", "experiment", "result", "problem"))
        for c in chunks:
            if c.startswith("\\section"):
                current = bool(core_titles.search(c)); continue
            section_core.append((c, current))
        for chunk, is_core in section_core:
            for p in re.split(r"\n\s*\n", chunk):
                ptxt = prose_of(p)
                if len(re.findall(r"[\u4e00-\u9fff]" if ZH else r"[A-Za-z]{3,}", ptxt)) < (60 if ZH else 30):
                    continue
                if "〔填写" in p or "\\draftnote" in p:
                    continue
                first = sentences_of(ptxt)[:1]
                if first:
                    outline.append(f"- ({name}) {first[0][:120]}")
                if not is_core:
                    continue
                concrete = bool(re.search(r"\d", p) or re.search(r"\\(?:eq)?ref\{|\\cite|\$[^$]+\$", p)
                                or re.search(r"例如|譬如|比如|for example|e\.g\.", p))
                if not concrete:
                    problems.append(f"{name}: paragraph with nothing concrete (no number, equation, "
                                    f"table/figure reference, citation or example): '{ptxt.strip()[:50]}'")
                last = sentences_of(ptxt)[-1:] if sentences_of(ptxt) else []
                if last and re.match(ZH_SUMMARY_TAIL if ZH else SUMMARY_TAIL, last[0].strip(), re.I):
                    problems.append(f"{name}: paragraph closes on a summary sentence: '{last[0][:60]}'")

        # 26: citation clusters
        for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", stripped):
            keys = [k for k in m.group(1).split(",") if k.strip()]
            if len(keys) > TH["cluster"]:
                problems.append(f"{name}: citation cluster of {len(keys)} keys -- give each work one "
                                f"specific sentence or cite the survey")

    # 17 (whole manuscript): "to the best of our knowledge" once in the body, next to the priority claim it qualifies
    if len(novelty_hits) > 1 and genre == "paper":
        problems.append(f"novelty hedge '{novelty_hits[0][1]}' {len(novelty_hits)} times outside the abstract "
                        f"({', '.join(w for w, _ in novelty_hits[:4])}) -- keep it once, next to the priority claim it "
                        f"qualifies; let the related-work comparison carry the others")

    # 18: naming budget -- acronyms and coined compound names (whole manuscript)
    whole = strip_comments("\n".join(read_src(p) for p in SOURCES))
    defs = re.findall(r"[（(]([A-Z][A-Za-z]{1,5})[)）]", whole)
    seen: dict[str, int] = {}
    for a in defs:
        if a.upper() == a or a in COMMON_ACRONYMS:
            seen.setdefault(a, 0)
    for a in seen:
        seen[a] = len(re.findall(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(a), whole)) - 1
    self_made = {a: n for a, n in seen.items() if a not in COMMON_ACRONYMS}
    notes.append("acronyms: " + ", ".join(f"{a}({n} uses)" for a, n in sorted(seen.items())) if seen else "acronyms: none")
    if len(self_made) > TH["self_acronyms"]:
        weak = [a for a, n in self_made.items() if n < TH["acronym_min_uses"]]
        # one self-made acronym (the method's own name) is free; every further one must earn its keep
        if len(self_made) - 1 > len(self_made) - 1 - len(weak) or len(weak) >= len(self_made):
            problems.append(f"self-made acronyms {sorted(self_made)}: beyond the method's own name, an "
                            f"acronym needs >= {TH['acronym_min_uses']} uses (weak: {weak})")
    for a, n in seen.items():
        if n <= 2:
            notes.append(f"acronym {a} defined but used {n} times -- spell it out and drop it")
    if ZH:
        for m in sorted(set(re.findall(r"[\u4e00-\u9fff]{2,6}(?:感知|驱动|增强|自适应)[\u4e00-\u9fff]{0,4}(?:机制|模块|框架|策略|网络)", whole))):
            problems.append(f"coined compound name: {m} -- name the mechanism with existing terms")
    else:
        for m in sorted(set(re.findall(r"(?<![.!?]\s)(?<!\n)\b((?:[A-Z][a-z]+[- ]){2,}[A-Z][a-z]+)\b", whole))):
            if any(w.lower() in NAME_ADJ for w in re.split(r"[- ]", m)):
                problems.append(f"coined name with an effect adjective: '{m}' -- describe the mechanism, not its merit")
            else:
                notes.append(f"title-case compound '{m}' -- use lower case unless it is the method's name")
        for m in sorted(set(re.findall(r"\b\w+-%s-\w+-%s\b|\b\w+-%s\s+\w+-%s\b" % (SUFFIX, SUFFIX, SUFFIX, SUFFIX), whole))):
            problems.append(f"stacked modifier chain: '{m}'")

    # 22: the abstract is one paragraph
    if ZH:                                                      # \section*{摘要} in LaTeX, a "摘要" heading in Markdown
        m = re.search(r"\\section\*?\{\s*(?:中文)?摘\s*要\s*\}(.*?)"
                      r"(?=\\vspace|(?:\\noindent\s*)?\\textbf\{关键词|^\s*关键词\s*[:：]|\\section|\Z)", whole, re.S | re.M)
        abstract_text = m.group(1) if m else None
    elif abstract_text is None:                                 # standalone use: find the abstract ourselves
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", whole, re.S) or \
            re.search(r"\\section\*?\{\s*abstract\s*\}(.*?)"
                      r"(?=(?:\\noindent\s*)?\\textbf\{(?:keywords|key words|index terms)|^\s*(?:keywords|index terms)\s*[:：]|\\section|\Z)",
                      whole, re.S | re.M | re.I)
        abstract_text = m.group(1) if m else None
    if abstract_text is not None:
        inner = re.sub(r"^\s*\\noindent", "", abstract_text.strip())
        if re.search(r"\n\s*\n", inner.strip()) or re.search(r"\\par(?![A-Za-z])", inner):
            problems.append("abstract is broken into paragraphs -- a single paragraph, six sentences")

    # 27: reverse outline for the logic pass
    if outline and ROOT is None:
        notes.append(f"reverse outline: {len(outline)} paragraphs, not written -- pass --outline-dir <folder> "
                     f"to get reverse-outline.md (keep it out of the manuscript folder)")
    elif outline:
        ROOT.mkdir(parents=True, exist_ok=True)
        out = (ROOT / ("reverse-outline-zh.md" if ZH else "reverse-outline.md"))
        out.write_text("# Reverse outline (first sentence of every paragraph)\n\n" + "\n".join(outline) + "\n",
                       encoding="utf-8")
        notes.append(f"reverse outline: {out} ({len(outline)} paragraphs) -- read it top to bottom; "
                     f"it must argue on its own")

    # ---- 30-33: vocabulary, symbols & hyphens, proofs, scaffolding --------------
    REL = r"=|\\le\b|\\leq\b|\\ge\b|\\geq\b|\\neq\b|\\equiv\b|\\subseteq\b|\\subset\b|(?<![<>\\])<(?![<])|(?<![<>\\])>(?![>])"
    DISPLAY = r"\\begin\{(?:align|equation|gather|multline|eqnarray|alignat|flalign)\*?\}|\\\["
    camel_seen: dict[str, int] = {}
    for src in STYLE_SOURCES:
        raw = read_src(src)
        stripped = strip_comments(raw)
        prose = prose_of(raw)
        low = prose.lower()
        name = src.name
        sentences = sentences_of(prose)
        n_words = len(re.findall(r"[A-Za-z]{2,}", prose)) if not ZH else len(re.findall(r"[\u4e00-\u9fff]", prose))

        # 30: obscure vocabulary ------------------------------------------------
        hits: list[str] = []
        if ZH:
            for w in ZH_OBSCURE:
                c = prose.count(w)
                if c:
                    hits += [w] * c
        else:
            for w in OBSCURE:
                if w in TH["_vocab"]:
                    continue                                        # the venue writes it: allowed
                c = len(re.findall(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(w), low))
                if c:
                    hits += [f"{w} -> {OBSCURE[w]}"] * c
        if len(hits) > TH["obscure"]:
            problems.append(f"{name}: {len(hits)} obscure words where the field writes a plain one: "
                            f"{sorted(set(hits))[:6]}")
        elif hits:
            notes.append(f"{name}: obscure word(s) {sorted(set(hits))} -- prefer the field's usual word")
        loose: list[str] = []                                       # the other end: colloquial words and contractions
        if ZH:
            loose = [w for w in ZH_COLLOQUIAL for _ in range(prose.count(w))]
        else:
            for pat, better in COLLOQUIAL.items():
                for m in re.finditer(r"(?<![A-Za-z-])(?:%s)(?![A-Za-z])" % pat, low):
                    word = m.group(0).strip()
                    if word not in TH["_vocab"]:
                        loose.append(f"{word} -> {better}")
            loose += [f"{m.group(0)} -> write it out" for m in re.finditer(CONTRACTION, low)]
            loose += [f"{s.split()[0]} (sentence-initial) -> therefore / in addition" for s in sentences
                      if s.lower().startswith(COLLOQUIAL_OPENERS) and not s.lower().startswith("so far")]
            n_so = len(re.findall(r", so (?!that\b|far\b|as\b|called\b)", low))
            if n_so >= 5 and per_k(n_so, n_words) > TH["so_clause_per_k"]:
                notes.append(f"{name}: {n_so} clauses joined by ', so' ({per_k(n_so, n_words):.1f} per 1000 words, limit "
                             f"{TH['so_clause_per_k']}) -- write 'and therefore' or 'hence', or split the sentence")
        if len(loose) > TH["colloquial"]:
            problems.append(f"{name}: {len(loose)} colloquial words where a paper uses the written form: {sorted(set(loose))[:6]}")
        elif loose:
            notes.append(f"{name}: colloquial word(s) {sorted(set(loose))} -- use the written form")

        # 31: symbols and hyphens -----------------------------------------------
        keep_nl = lambda m: "\n" * m.group(0).count("\n")                          # line numbers must match the source
        body_nd = re.sub(r"\\begin\{(%s)\}.*?\\end\{\1\}" % MATH_ENVS, keep_nl, stripped, flags=re.S)   # keep inline math
        body_nd = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", keep_nl, body_nd, flags=re.S)
        for mac, n in STRUCTURAL_MACROS.items():                                     # captions, figure placeholders, notes are not prose
            body_nd = strip_macro(body_nd, mac, n)
        for i, line in enumerate(body_nd.splitlines(), 1):
            exempt = "style-exempt" in line
            if exempt:
                continue
            if re.search(r"[→⇒↑↓⇐⇔]", line) or re.search(r"\$\s*\\(?:to|rightarrow|Rightarrow|longrightarrow|uparrow|downarrow|nearrow|searrow)\s*\$", line):
                problems.append(f"arrow standing in for words at {name}:{i} -- write 'leads to' / 'higher is better'")
            if re.search(r"[×÷≈≤≥]", line) or re.search(r"(?<![\w$])[+\u2212]\d+(?:\.\d+)?\s*(?:\\?%|pp\b|points?\b)", line) \
                    or re.search(r"\b\d+(?:\.\d+)?\s*[×x]\s*(?:faster|slower|fewer|more|larger|smaller|speed)", line) \
                    or re.search(r"\$\s*\d+(?:\.\d+)?\s*\\times\s*\$", line):
                problems.append(f"operator standing in for words at {name}:{i} -- 'three times faster', 'an increase of 2.1 points'")
            if "±" in line and not re.search(r"\d\s*±\s*\d", line):
                problems.append(f"'±' outside a mean±std pair at {name}:{i}")
            if re.search(r"(?<!\d)~\s*\d", line):
                notes.append(f"'~' for 'about' at {name}:{i} -- write 'about'")
        # tables: direction arrows and +/- markers belong in the caption, not the cells
        for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|longtable)\}(.*?)\\end\{\1\}", stripped, re.S):
            tbl = m.group(2)
            line = stripped[: m.start()].count("\n") + 1
            if re.search(r"[→⇒↑↓]|\\(?:uparrow|downarrow|nearrow|searrow|rightarrow)\b", tbl):
                problems.append(f"{name}:{line} table uses arrow glyphs -- say 'lower is better' in the caption")
            if re.search(r"\(\s*[+\u2212-]\s*\)|\+/[\u2212-]|(?<![\w$])[+\u2212]\d", tbl):
                notes.append(f"{name}:{line} table carries +/- markers -- give the quantity its own column with a unit")
        if ZH:                                                      # Chinese punctuation: curly quotes, full-width marks
            src_lines = raw.splitlines()
            for i, line in enumerate(prose.splitlines(), 1):
                if "style-exempt" in (src_lines[i - 1] if i <= len(src_lines) else ""):
                    continue
                if re.search(r'(?<!\\)"[^"\n]*[\u4e00-\u9fff][^"\n]*(?<!\\)"', line):
                    problems.append(f"ASCII straight quotes around Chinese text at {name}:{i} -- use the curly quotes \u201c \u201d")
                hw = re.search(r"(?<=[\u4e00-\u9fff])[ \t]*[,;:]|[,;:][ \t]*(?=[\u4e00-\u9fff])", line)
                if hw:
                    notes.append(f"half-width '{hw.group(0).strip()}' next to a Chinese character at {name}:{i} -- use the full-width mark")
        if not ZH:
            chains = [w for w in re.findall(r"\b[A-Za-z]+(?:-[A-Za-z]+){2,}\b", prose) if w.lower() not in HYPHEN_OK]
            for w in sorted(set(chains)):
                problems.append(f"{name}: hyphen chain '{w}' -- rewrite as a phrase or a defined term")
            for m in re.finditer(r"\b(non|pre|re|sub|multi|co|semi|anti|inter|intra|post|over|under)-([a-z]{3,})\b", low):
                hy, solid = m.group(0), m.group(1) + m.group(2)
                if hy in TH["_hyphenated"]:
                    continue
                if solid in PREFIX_SOLID or solid in TH["_vocab"]:
                    notes.append(f"{name}: '{hy}' -- the field writes '{solid}'")
            n_hy = len(re.findall(r"\b[A-Za-z]+-[A-Za-z]+\b", prose))
            if n_words >= 200 and per_k(n_hy, n_words) > TH["hyphen_per_k"]:
                notes.append(f"{name}: {per_k(n_hy, n_words):.0f} hyphenated compounds per 1000 words (limit {TH['hyphen_per_k']})")
            for cm in re.findall(r"(?<![\\\w])[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", prose):      # not \MacroNames
                if cm not in CAMEL_OK and cm != method_name:
                    camel_seen[cm] = camel_seen.get(cm, 0) + 1

        # 32: proofs and derivations ---------------------------------------------
        for m in re.finditer(r"\\begin\{proof\}(.*?)\\end\{proof\}", stripped, re.S):
            body = m.group(1)
            line = stripped[: m.start()].count("\n") + 1
            n_disp = len(re.findall(DISPLAY, body))
            words = len(re.findall(r"[A-Za-z]{2,}", prose_of(body))) if not ZH else len(re.findall(r"[\u4e00-\u9fff]", prose_of(body)))
            if words > TH["proof_words"] and n_disp == 0:
                problems.append(f"{name}:{line} proof of {words} words with no displayed derivation -- "
                                f"set the steps in an align environment, one step per line")
            for im in re.finditer(r"\$([^$]+)\$", body):
                if len(re.findall(REL, im.group(1))) >= 2:
                    problems.append(f"{name}:{line} inline relation chain inside a proof: ${im.group(1)[:50]}$ -- one step per line in align")
                    break
        for im in re.finditer(r"\$([^$]+)\$", body_nd):
            if len(re.findall(REL, im.group(1))) >= 3:
                ln = body_nd[: im.start()].count("\n") + 1
                problems.append(f"{name}:{ln} inline chain of {len(re.findall(REL, im.group(1)))} relations -- a derivation belongs in align, not in a sentence")
        for m in re.finditer(r"\\begin\{(align|alignat|flalign|eqnarray|gather)\*?\}(.*?)\\end\{\1\*?\}", stripped, re.S):
            blk = m.group(2)
            if blk.count("\\\\") >= 2 and not re.search(r"\\label|\\text\{|&&|\\tag", blk):
                notes.append(f"{name}:{stripped[: m.start()].count(chr(10)) + 1} {blk.count(chr(92) * 2) + 1}-line derivation with no step justification or label -- add \\text{{(by ...)}} or a label per step")

        if display_style == "cited":                              # numbered displays, house style of the manuscript skills
            numbered = r"\\begin\{(equation|align|alignat|flalign|gather|multline|eqnarray)\}(.*?)\\end\{\1\}"
            cite = r"\\(?:eq|auto|c|C)?ref\*?\{([^}]*)\}"
            for m in re.finditer(numbered, stripped, re.S):
                line = stripped[: m.start()].count("\n") + 1
                if "style-exempt" in (raw.splitlines() + [""] * line)[line - 1]:      # the \begin line carries the exemption
                    continue
                blk = re.sub(r"\\begin\{(cases|aligned|split|array|[pbvBV]?matrix)\}.*?\\end\{\1\}", "X", m.group(2), flags=re.S)
                labels = set(re.findall(r"\\label\{([^}]*)\}", blk))
                rows = [re.sub(r"\\(?:label\{[^}]*\}|nonumber\b|notag\b)|\s", "", r) for r in re.split(r"\\\\", blk)]
                bad = next((r[-1] for r in rows if r and r[-1] in ",.;"), None)
                if bad:
                    problems.append(f"{name}:{line} numbered display ends a row with '{bad}' -- no punctuation after a numbered "
                                    f"equation (the sentence before it ends with its number)")
                before = stripped[: m.start()].rstrip()
                para = before[before.rfind("\n\n") + 1:] if "\n\n" in before else before
                lead = re.split(r"(?<=[.!?])\s+", para.strip())[-1] if para.strip() else ""
                cited = {k.strip() for g in re.findall(cite, lead) for k in g.split(",")}
                if labels and (not before.endswith(".") or not (cited & labels)):
                    problems.append(f"{name}:{line} numbered display is not introduced by a complete sentence that cites it -- "
                                    f"end the sentence before it with the number, e.g. 'is given by Eq.~\\eqref{{{sorted(labels)[0]}}}.'")
                after = re.match(r"[ \t]*\n?[ \t]*(?:\\noindent\s*)?([a-z]+)", stripped[m.end():])
                if after:
                    problems.append(f"{name}:{line} the text after a numbered display continues its sentence ('{after.group(1)} ...') -- "
                                    f"start a new sentence, e.g. 'In Eq.~\\eqref{{...}}, ...'")

        # 33: scaffolding ---------------------------------------------------------
        groups = 0
        if ZH:
            groups += len(re.findall(r"（一）.*?（二）", prose, re.S)) + len(re.findall(r"（1）.*?（2）.*?（3）", prose, re.S))
            groups += len(re.findall(r"首先.{0,200}?其次", prose, re.S))
        else:
            groups += len(re.findall(r"\(i\).*?\(ii\).*?\(iii\)", low, re.S))
            groups += len(re.findall(r"\(1\).{1,300}?\(2\).{1,300}?\(3\)", low, re.S))
            groups += len(re.findall(r"\b(?:first|firstly),.{1,400}?\b(?:second|secondly),", low, re.S))
        if groups > TH["enum_groups"]:
            problems.append(f"{name}: {groups} enumerated sequences ((i)(ii)(iii) / First, Second, ...) -- "
                            f"budget {TH['enum_groups']}; let the order of the sentences carry the structure")
        sec_title = ""
        for chunk in re.split(r"(\\section\*?\{[^}]*\})", stripped):
            if chunk.startswith("\\section"):
                sec_title = chunk.lower(); continue
            in_intro = "intro" in sec_title or "intro" in name.lower() or "引言" in sec_title or "绪论" in sec_title
            in_concl = any(k in sec_title or k in name.lower() for k in ("conclu", "discussion", "结论", "总结", "讨论"))
            for para in re.split(r"\n\s*\n", chunk):
                ptxt = prose_of(para).strip()
                if not ptxt:
                    continue
                head = ptxt[:60].lower()
                if (head.startswith(ZH_SUMMARY_OPENERS if ZH else SUMMARY_OPENERS)) and not in_concl:
                    problems.append(f"{name}: summary paragraph outside the conclusion: '{ptxt[:50]}'")
                if (head.startswith(ZH_ROADMAP_OPENERS if ZH else ROADMAP_OPENERS)) and not in_intro:
                    problems.append(f"{name}: roadmap paragraph outside the introduction: '{ptxt[:50]}'")
        if not ZH and n_words >= 100:
            parens = len(re.findall(r"\((?!\s*\d{4}\))", prose))
            if 100.0 * parens / n_words > TH["paren_per_100"]:
                notes.append(f"{name}: {parens} parentheticals in {n_words} words -- cut asides or make them sentences")
            ie = len(re.findall(r"\b(?:i\.e\.|e\.g\.|etc\.)", low))
            if ie > TH["ie_eg"]:
                notes.append(f"{name}: {ie} i.e./e.g./etc. (limit {TH['ie_eg']}) -- say 'for example' or name the thing")
        n_lists = len(re.findall(r"\\begin\{(?:itemize|enumerate)\}", stripped))
        if n_lists > TH["lists"]:
            notes.append(f"{name}: {n_lists} bullet lists in running text -- prose sections carry structure in sentences")
    if len(camel_seen) > TH["camel_names"]:
        problems.append(f"CamelCase coined names {sorted(camel_seen)} -- only the method's own name may be one "
                        f"(pass --method-name); the rest are ordinary terms in lower case")
    elif camel_seen and method_name:
        notes.append(f"CamelCase name {sorted(camel_seen)} besides the method's name {method_name!r}: fine for a product or "
                     f"a data set, lower case for a mechanism of the paper")
    elif camel_seen:
        notes.append(f"CamelCase name {sorted(camel_seen)} taken as the method's name; pass --method-name to confirm")

    return problems, notes


def looks_chinese(paths) -> bool:
    text = "".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in paths)
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return cjk > 0.3 * max(len(re.findall(r"[\u4e00-\u9fffA-Za-z]", text)), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help=".tex / .md / .txt files; sections are checked one by one")
    ap.add_argument("--zh", action="store_true", help="Chinese text (default: auto-detect)")
    ap.add_argument("--baseline", type=Path, default=Path(__file__).resolve().parent / "style_baseline.json")
    ap.add_argument("--outline-dir", type=Path, default=None,
                    help="write reverse-outline.md into this folder (default: the outline is counted, not written)")
    ap.add_argument("--method-name", default=None, help="the one CamelCase name allowed (the method's own name)")
    ap.add_argument("--genre", choices=("paper", "rebuttal", "letter"), default="paper",
                    help="rebuttal / letter: concessions and courtesy phrases are notes, scope statements are not checked")
    ap.add_argument("--display-style", choices=("sentence", "cited"), default="sentence",
                    help="cited: a numbered display carries no closing punctuation, follows a sentence that cites its "
                         "number and is followed by a new sentence (item 32); sentence: displays are punctuated as part "
                         "of their sentence (default)")
    a = ap.parse_args()
    zh = a.zh or looks_chinese(a.files)
    problems, notes = run_style_checks(a.files, zh=zh, baseline=a.baseline,
                                       root=a.outline_dir, method_name=a.method_name,
                                       genre=a.genre, display_style=a.display_style)
    print(f"files   : {len(a.files)}" + (" (zh)" if zh else "") + ("" if a.genre == "paper" else f" ({a.genre})"))
    for n in notes:
        print(f"  note   {n}")
    for p in problems:
        print(f"  FAIL   {p}")
    print()
    if problems:
        print(f"{len(problems)} problem(s) found.")
        sys.exit(1)
    print("all style checks passed.")
