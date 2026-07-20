# References

All entries below were verified by fetching the primary source (arXiv abstract
page or the cited blog). Where a source was only search-corroborated and not
individually fetched, it is marked **[indexed, not fetched]** — do not treat those
as independently verified here.

## Correction to the brief

The task brief bundled "WAREX / ReliabilityBench" under one arXiv ID. These are
**two distinct papers**, and the ID given resolves to only one of them:

- **arXiv 2601.06112** is *ReliabilityBench: Evaluating LLM Agent Reliability
  Under Production-Like Stress Conditions* (Aayush Gupta, Jan 2026).
- **WAREX** is a **separate** paper — *WAREX: Web Agent Reliability Evaluation on
  Existing Benchmarks*, **arXiv 2510.03285** (Oct 2025).

EvalTrust cites them separately. This correction is itself an instance of the
discipline the tool is about: verify a citation against its primary source before
building on it.

## Motivating literature (from the brief, verified)

1. **AgentProp-Bench** — *Evaluating Tool-Using Language Agents: Judge
   Reliability, Propagation Cascades, and Runtime Mitigation in AgentProp-Bench*,
   B. Gurram, **arXiv 2604.16706** (Apr 2026). Substring scoring agrees with human
   labels at Cohen's κ = 0.049 (chance level); a three-LLM ensemble reaches only
   κ = 0.432 with a ~13pp conservative bias. Motivates **axis 1**.
2. **ReliabilityBench** — A. Gupta, **arXiv 2601.06112** (Jan 2026). Repeated
   execution reveals consistency (pass^k), perturbation (ε), and fault-tolerance
   (λ) axes; single-run scores are not reliability. Motivates **axis 3**.
3. **Confident AI / DeepEval blog** — K. Vongthongsri, *LLM Agent Evaluation
   Metrics in 2026* (Jun 2026), https://www.confident-ai.com/blog/llm-agent-evaluation-complete-guide.
   "An end-to-end score tells you that something broke, not which component
   broke." A **vendor blog**, not peer-reviewed. Motivates **axis 2**.
4. **Beyond Function Calling** — Y. Tian, Z. Shi, Y. Zhou, B. Zhao,
   **arXiv 2606.25819** (Jun 2026). ToolBench-X injects five hazard types
   (specification drift, invocation error, execution failure, output drift,
   cross-source conflict). Tool-environment unreliability as a failure axis.

_Caveat:_ (1), (2), (4) are recent, low-citation single-/small-team preprints.
They exist and state the described claims, but are not landmark consensus works.

## Established ground-truth sources

### LLM-as-a-judge reliability / bias
5. *A Survey on LLM-as-a-Judge*, Gu, Jiang, Shi et al., **arXiv 2411.15594** (2024).
6. *Reliability without Validity: ... LLM-as-a-Judge Models Across Agreement,
   Consistency, and Bias*, **arXiv 2606.19544** (2026). ~541k judgments, 21 judges;
   high test-retest reliability coexisting with severe position bias and large
   κ-deflation vs exact-match. **[indexed, not fetched]**

### Non-determinism / variance; pass@k / pass^k
7. *The Good, The Bad, and The Greedy: Evaluation of LLMs Should Not Ignore
   Non-Determinism*, Song et al., **arXiv 2407.10457** (2024).
8. *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*,
   Sierra, **arXiv 2406.12045** (2024). **Origin of pass^k**; >60% single-run
   success drops to <25% at pass^8.
9. *The Non-Determinism of Small LLMs...*, **arXiv 2509.09705** (2025).
   **[indexed, not fetched]**

### Failure attribution / error localization
10. *Which Agent Causes Task Failures and When? On Automated Failure Attribution
    of LLM Multi-Agent Systems*, Zhang, Yin, Zhang et al., **arXiv 2505.00212**
    (2025). Who&When dataset; best method 53.5% at naming the responsible agent,
    **14.2% at pinpointing the failing step**. Anchors **axis 2**'s thesis that
    much failure attribution is not trace-supported.
11. *Who Broke the System? Failure Localization in LLM-Based Multi-Agent
    Systems*, **arXiv 2607.07989** (2026). **[indexed, not fetched]**

### Tool / environment unreliability
12. τ-bench (8) and ToolBench-X (4), above.

### Metric / determinism heritage EvalTrust reuses
13. pass@k unbiased estimator: *Evaluating Large Language Models Trained on Code*
    (Codex/HumanEval), Chen et al., **arXiv 2107.03374** (2021).

### Real task set
14. **GSM8K** — *Training Verifiers to Solve Math Word Problems*, Cobbe, Kosaraju,
    Bavarian, Chen, Jun, Kaiser, Plappert, Tworek, Hilton, Nakano, Hesse, Schulman,
    **arXiv 2110.14168** (2021). Data: github.com/openai/grade-school-math
    (**MIT license**, "Copyright (c) 2021 OpenAI"; repo archived read-only Apr 2026).
    Verified against the arXiv page and the LICENSE file; test-split schema
    (`question`, `answer` ending in `#### N`) confirmed from the raw file.
    _Caveat carried from verification:_ integer-only final answers were confirmed on
    sampled lines, not enumerated over all 1,319 test rows; the parser fails loudly
    rather than mislabel if a selected item is non-integer.
