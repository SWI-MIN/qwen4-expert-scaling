# Reanalyze the release

[繁體中文](README.zh-TW.md) · [Methods](../methodology/README.md) · [Rebuild tasks and rerun inference](../replay/README.md)

From a clean checkout on Linux, use Python 3.10+ and NumPy 2.2.6 for the final step. If needed, install the pinned package in a separate environment with `python3 -m pip install numpy==2.2.6`. Run with assertions enabled.

~~~sh
sha256sum -c SHA256SUMS
python3 -B reproduction/analyze.py
python3 -B reproduction/figures.py
python3 -B reproduction/verify.py
~~~

The first command checks release integrity. The next two overwrite the five derived CSVs and 18 SVGs in place. Floating-point formatting can vary with Python versions. The final step independently checks 12 rows in validation.json including 2,000-draw stratified intervals, raw p and Holm p. It also checks the fixed E2 family and checks counts, paired changes and timing totals across all 18 archived matrices. No API, GPU, dataset or model is needed for analysis. The scripts do not rebuild the archived engine tables, PDFs, source text grades or the repetition estimate.

## Reading results/

- **trials.csv** contains 30,444 committed responses. The key is stage, split, config, strategy, item and seed_id. Pair within the intended comparison by item and seed_id. The integer IDs are surrogates, not raw RNG seeds. Family links related items. Domain 1–10 follows paper §5.1. Level 0–3 denotes difficulty, −2 pilot and −3 pressure. Use split=historical for the six historical items (three pilot, two L0, one L3). Correct is binary. Stop distinguishes eos, context, no_answer. Input, generated and think sum tokens over calls, with think included in generated. Seconds sum response and tool time. Budget_hit is blank for high and 1 if any budgeted call reached 8,192, otherwise 0.
- Stages 2 and 3 give fixed and dynamic main and repeat splits. Compare dynamic results with stage 2 stock. The repeat split uses two additional seeds per sampled item. Stages 2x/3x provide confirmation, mapped to rules by **confirm.csv**. A baseline can serve multiple confirmations. Stage 4 contains think and historical, stage 5 sealed, and 4p the subsequent pressure check. Strategy 8192 identifies the budget arm.
- **main.csv** aggregates profiles. Gains and losses use the matched stock subset. Repeat flips compare each new attempt to its original. Changed items count any flip. Missing higher tiers for Top-16+A are blank. **arms.csv** pairs strategies. **pressure.csv** gives cell means and solves. **influence.csv** partitions the 180 reasoning items by any natural response above 16K. **routes.csv** aggregates **routing.csv** by profile and graph type. Each count is a layer-row decision.
- **matrices/** contains six frozen sets of 5.1 scores, 5.2 paired changes and 5.3 costs. Folder 23 recombines 2 and 3, adding no new trials. K08 means Top-8, K16A means Top-16+A. Strategy follows the underscore. Domain 0 and difficulty −1 aggregate all. Blank means unavailable. In 5.1, flips count items with mixed outcomes *within the split*. Paired macro uses the intersection across all profiles in that table, which can shrink to the basic tier. In 5.2, delta_tokens and delta_seconds are means of subject minus reference for generated tokens and response seconds. Family limits resample families within strata. In 5.3, very_long and severe thresholds are >16K and >32K. Wasted means wrong above 16K. Rescue denominators require a stock context failure.
- **sources.csv** counts items once in each of main, think and sealed using natural stock. he/mb = EvalPlus, gs = GSM8K, all/pro = MMLU variants, bf/live = offline BFCL-derived subsets, tw = TMMLU+, local = generated or transformed tasks. See **sources.json** for origin metadata, **timing.json** for aggregate background flags and the [methods](../methodology/README.md) for remaining files.

The [paper](../paper/paper.md) distinguishes confirmatory from exploratory comparisons. The [replay kit](../replay/README.md) reconstructs tasks for fresh inference. Original responses, reasoning and private logs remain unavailable.
