# Real task set source

- Dataset: GSM8K test split, 15 problems at a fixed stride (indices [0, 87, 174, 261, 348, 435, 522, 609, 696, 783, 870, 957, 1044, 1131, 1218]).
- Paper: Cobbe et al., *Training Verifiers to Solve Math Word Problems*, arXiv 2110.14168 (2021).
- Data: https://github.com/openai/grade-school-math (MIT license).
- Fetched from: https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

Ground truth is the objective integer marked by '#### N' in each answer.
