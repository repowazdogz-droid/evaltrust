# Distribution draft (UNSENT)

Intended venue: a technical post for an LLM-evaluation audience (personal blog or
a scalable-oversight forum). Not posted. Roughly 300 words.

---

**When judges agree, are they independent? And who should check the checker?**

Two pre-registered experiments on LLM-as-judge reliability, run on 600 items with
objective machine-checkable ground truth (GSM8K integer keys and MBPP unit-test
execution) and 19 judges spanning Anthropic, OpenAI, Google, and six open-weight
local models. No judge grades an answer it generated, enforced in code. Every
number recomputes from committed raw model outputs.

First result. Across 171 judge pairs, error correlation is strong and universal:
mean phi 0.567, 95% CI [0.483, 0.638] from a bootstrap clustered over judges, and
every pair is positive. But high agreement did not admit low accuracy on this
roster, so agreement is not overstating accuracy here. It is overstating
independence. A panel of these judges is worth far less than its count, because
they make the same mistakes on the same items. This replicates recent work
(Kohli, arXiv:2605.29800; Ding, arXiv:2607.08065) on a machine-checkable substrate.

Second result, which is the less-charted one. When a meta-judge grades another
judge's verdict without seeing ground truth, sharing a vendor with that judge
makes it worse: it catches 10 percentage points fewer of the judge's false
passes (−0.102, CI [−0.151, −0.051], p 0.011), and self-grading is the extreme.
Stacked oversight inherits the bias it is meant to catch. Whether the mechanism
is agreeableness or genuine blindness, our data cannot separate, and we say so.

Two honest limits. Ground truth is a machine key, not human-labelled, so the
judged property is final-answer correctness, not reasoning validity. And the
meta-judge mechanism is open.

Pre-registration, both amendments, a full deviations log with the timing of every
change, and the raw outputs are in the repository, tagged v0.2:
https://github.com/repowazdogz-droid/evaltrust/tree/v0.2. A reader can recompute
the correlation without trusting our arithmetic.

---

*Posting is gated on approval. Nothing has been sent.*
