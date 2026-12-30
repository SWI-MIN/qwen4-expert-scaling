# Inference-Time Expert Scaling in Qwen4-35B-A3B

**Accuracy, Reasoning Efficiency, and Long-Tail Failure Analysis**

SWI-MIN　·　Technical report　·　30 December 2026　·　v1.2

## Abstract

Does activating more experts per token make a local agent more reliable and faster on a single RTX 5080? We held the quantized weights and 256K context constant across 11 fixed profiles and eight dynamic routing policies. We reserved 200 items to check whether the main results carried over.

Stock Top-8 solved 864 of 1,000 main items. Fixed Top-12 solved 23 more. Total response time including failures divided by correct answers rose from 6.23 to 6.63 seconds. D7, the highest scoring dynamic policy, solved 25 more at 8.77 seconds per correct answer. It averaged 15.90 experts on decode graphs including retests. D7 gained seven held-out answers, with a paired 95% interval spanning zero.

**Deployment judgment.** Where latency permits, try Top-12 without Alpha under natural high reasoning. Keep Top-8 for time-sensitive work. We have yet to establish a general improvement over stock routing.

![Accuracy and cost on the main set. Top-12+A, Top-10, Top-12 and D7 form the empirical frontier among complete profiles.](../figures/11.svg)

*Fig. 11 · Accuracy and cost on the main set. Top-12+A, Top-10, Top-12 and D7 form the empirical frontier among complete profiles.*

**New in this edition**　The supplement compares LUNA, ASTRA, Top-8 and Top-12 and examines 27 shared misses.

**Keywords**　mixture of experts, inference-time compute, adaptive routing, long tails, paired evaluation

---

## 1　Questions and prior evidence

The [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) describes 256 routed experts, eight active per token, plus a shared expert. We change only the routed branch. Increasing K introduces lower-weight experts and, without Alpha, changes the original coefficients at the same router input. Where are the gains, what do they cost, and does extreme reasoning become less frequent?

![Routing at a single layer for one token. The shared expert is unchanged.](../figures/01.svg)

*Fig. 1 · Routing at a single layer for one token. The shared expert is unchanged.*

### Why community reports differ

In a [community experiment in SGLang](https://github.com/sgl-project/sglang/issues/57122) on a 96 GB RTX PRO 6000 with NVFP4 and FP8 KV, fixed 16 under high reasoning rose from 150/210 to 157/210 with token_alpha. Two stock runs scored 144 and 139. A [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/issues/34540) reported 20 to 21 solves in one condition on a 34-item software engineering subset involving IQ3_XXS, MTP and a reasoning budget. The test sets differ, so we do not subtract scores across studies.

[AgrillaMoE](https://github.com/vagrillo/AgrillaMoE/blob/main/docs/qwen4-35b-a3b-moe-expansion.md) also describes layer-specific expansion. [Watch Your Norms](https://arxiv.org/abs/2612.13386) primarily studies normalization under expert reduction. Our early plans cited these sources when considering fixed expansion, +A and dynamic routing. D1–D8 are the specific policies evaluated here. We use the overthinking and long-context papers below for context. Quantization, workload, runtime and timing differ. We cannot isolate the reason for disagreement.

### Reading guide

Sections 2–4 cover design and fixed K. Section 5 separates domain scores, paired outcomes and failure costs. Sections 6–9 cover routing, reasoning budgets, validation and pressure tests. Section 10 defines the scope of reproduction. Section 11 proposes a mechanism to investigate.

---

## 2　Methods and units

The system ran Ubuntu 24.04.5 with a Core Ultra 7 265K, about 62 GiB visible RAM, RTX 5080 16 GB and CUDA 12.8. A research build of llama.cpp b13683 (d5805a310) loaded Unsloth UD-IQ4_XS. We used one 262,144-token slot, Q8_0 keys and values, Flash Attention, no context shifting and no prompt cache. Batch size was 512 with microbatches of 256 and eight threads. Expert weights used RAM and a 5,632 MiB GPU cache.

![Both fixed and adaptive K can use a dynamic weight cache. Placement and expert count are separate decisions.](../figures/02.svg)

*Fig. 2 · Both fixed and adaptive K can use a dynamic weight cache. Placement and expert count are separate decisions.*

Temperature was 1, top-p 0.95 and sampling top-k 20. Sampling top-k limits candidate tokens. Its setting is separate from expert K. Natural high reasoning had no additional generation cap. Each item had a 3,600-second timeout and at most six tool turns. Success required a passing grade and normal completion. Timeouts, exhausted contexts and missing answers count against accuracy. Reasoning counts tokens before the first closing marker, or all generated tokens if unclosed, summed across calls.

### Tasks and grading

Each of ten domains contributes 100 main items at four approximate tiers (40/30/20/10). Tiers use structure, steps, subject level and input length as proxies. We adapted [EvalPlus](https://arxiv.org/abs/2305.01210), GSM8K, MMLU variants, BIG-bench, TMMLU+ and local rule and document tasks. Code uses executable tests. Other items use answer and rule checks. A BFCL-derived offline protocol simulates tools without web retrieval. The scores apply to this sample only.

[Task mix](../results/sources.csv) · [Sources and revisions](../results/sources.json) · [Scoring and routing details](../methodology/README.md)

---

## 3　From 19 profiles to six follow-ups

![Comparisons pair items within each phase. Validation uses 200 separate items. Pressure tests use six families.](../figures/04.svg)

*Fig. 4 · Comparisons pair items within each phase. Validation uses 200 separate items. Pressure tests use six families.*

| Component | Responses | Accounting |
|---|---:|---|
| Fixed | 12,400 | 10 × 1,200 plus 400 |
| Dynamic | 9,600 | 8 × 1,200 |
| Further checks | 3,740 | 2,420 fixed, 1,320 dynamic |
| Reasoning intervention | 2,232 | 6 × (180 + 6) × 2 |
| Held out | 2,400 | 6 × 200 × 2 |
| Pressure | 72 | 4 × 6 × 3 |
| Total | 30,444 | 27,504 planned − 800 + 3,740 |

**One response** identifies a profile, item, seed, strategy and stage. Profiles, seed changes and strategies reuse items. The controller counts only the final commit after retries. Confirmation records stay outside the main scores.

### Withdrawal

E1 screens overall basic skills, E2 individual domains, E3 extreme reasoning and E4 failure to finish. Only Top-16+A withdrew, under E2. In basic general knowledge it scored 28/40 vs 36/40 for stock, then 47/60 vs 55/60. Two gains and 18 losses gave one-sided deterioration p = 0.000201, about 0.0201 after Holm adjustment over 100 fixed-domain tests. Filter [confirmation items](../results/confirm.csv) to 2x, K16A, E2, domain 6 to exclude ten additional E1 items. The remaining 600 main items and 200 retests are missing by design.

We followed Top-8, Top-12, Top-16, D2, D3 and D7. D6–D8 were later additions. Interim observations informed the shortlist and intervention scope. Other omissions reflect selective follow-up. We locked validation tests before opening the held-out set. The full exploratory study was not preregistered.

---

## 4　Fixed K and Alpha

Let w be the descending router probabilities and S(K) the sum of the first K. Ordinary routing assigns wᵢ / S(K). With +A the denominator becomes S(8) at the same K. The original eight retain their coefficients and additional terms increase the total. The shared expert stays unchanged.

![Six uncalibrated values of K. The axis zooms in on 83% to 90% with stock at 86.4%.](../figures/05.svg)

*Fig. 5 · Six uncalibrated values of K. The axis zooms in on 83% to 90% with stock at 86.4%.*

![Alpha reduced accuracy in all five matched comparisons. The Top-16 pair shares only the basic tier.](../figures/07.svg)

*Fig. 7 · Alpha reduced accuracy in all five matched comparisons. The Top-16 pair shares only the basic tier.*

Top-12's gain did not grow monotonically with K. Top-20 still solved five more than stock, at a steep time cost. Top-24 solved 26 fewer. Alpha can reduce the tail at some K, but these data do not support enabling it by default here. Basic Top-16 fell from 367 to 342 with Alpha. That gap cannot be extrapolated to harder items.

---

## 4.1　Difficulty and seed stability

| Profile | Hits/N | L0 | L1 | L2 | L3 | Retest | Flips | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 864/1000 | 363 | 252 | 166 | 83 | 177 | 21 | 13 |
| Top-10 | 874/1000 | 360 | 258 | 172 | 84 | 180 | 24 | 17 |
| Top-10+A | 850/1000 | 353 | 252 | 170 | 75 | 171 | 23 | 19 |
| Top-12 | 887/1000 | 365 | 263 | 175 | 84 | 176 | 24 | 18 |
| Top-12+A | 854/1000 | 348 | 256 | 171 | 79 | 173 | 25 | 16 |
| Top-16 | 880/1000 | 367 | 267 | 165 | 81 | 182 | 22 | 17 |
| Top-16+A | 342/400 | 342 | — | — | — | — | — | — |
| Top-20 | 869/1000 | 360 | 255 | 171 | 83 | 172 | 22 | 17 |
| Top-20+A | 823/1000 | 350 | 244 | 153 | 76 | 166 | 30 | 24 |
| Top-24 | 838/1000 | 352 | 255 | 156 | 75 | 162 | 22 | 17 |
| Top-24+A | 828/1000 | 358 | 242 | 151 | 77 | 164 | 24 | 20 |
| D1 | 883/1000 | 363 | 266 | 176 | 78 | 177 | 21 | 15 |
| D2 | 879/1000 | 361 | 264 | 169 | 85 | 175 | 25 | 17 |
| D3 | 884/1000 | 363 | 266 | 169 | 86 | 184 | 20 | 14 |
| D4 | 866/1000 | 354 | 260 | 169 | 83 | 172 | 20 | 16 |
| D5 | 885/1000 | 365 | 266 | 171 | 83 | 180 | 16 | 13 |
| D6 | 863/1000 | 354 | 262 | 166 | 81 | 173 | 17 | 14 |
| D7 | 889/1000 | 361 | 269 | 173 | 86 | 176 | 24 | 16 |
| D8 | 872/1000 | 359 | 261 | 167 | 85 | 185 | 19 | 13 |

L0 through L3 show correct counts out of 400, 300, 200 and 100 respectively. Retest counts correct responses to 100 main items with two fresh seeds each (200 trials). Flips count each change from the original outcome. Changed counts distinct items with any flip out of 100. Dashes mark untested cells.

Top-12 gained 11 items at L1 and nine at L2, but only one at L3. With fresh seeds it scored 176/200 vs 177/200 for stock. A main-set lead need not persist across seeds.

---

## 5.1　Domain matrix

![Accuracy by domain (%). The starred row has 40 basic items per cell. All others have 100. Shading starts at 55%.](../figures/09.svg)

*Fig. 9 · Accuracy by domain (%). The starred row has 40 basic items per cell. All others have 100. Shading starts at 55%.*

C1 code generation, C2 code understanding and repair, C3 math, C4 logic, C5 science, C6 general knowledge, C7 Traditional Chinese, C8 instruction following, C9 tools and agents, C10 data and documents.

Top-10 cost just 5.73 seconds per correct answer, yet lost seven C10 items. It did not enter validation. Top-8 main C10 inputs covered 223 to 9,541 tokens. Section 9 checks much longer inputs.

---

## 5.1a　Trade-offs for agents

![The gray row gives stock accuracy. Other cells show percentage-point changes. Green marks gains and red marks losses. Columns are grouped by use.](../figures/10.svg)

*Fig. 10 · The gray row gives stock accuracy. Other cells show percentage-point changes. Green marks gains and red marks losses. Columns are grouped by use.*

**Core autonomy.** Across code understanding, logic, instructions and tools, Top-12 gained five percentage points on average. Misreading the instruction or choosing the wrong tool can derail retrieval downstream.

**Execution.** Code generation, math, Traditional Chinese and documents gained an average of 1.5 points. Top-12 tied stock on C10. D7 lost four items there. Agents working on documents warrant checks with real workload data.

**External knowledge.** Science and general knowledge fell by 1.5 points on average. Top-12 lost six in C6 and gained three in C5. Search may supply missing material. We did not measure recovery with retrieval.

These equal-weight averages within groups reflect a local use case. We retain every negative cell. Figure 9 covers all profiles, including those outside this eight-profile view. A single main item moves a domain by one percentage point. A small cell difference is weak evidence of stable regression.

---

## 5.2　Paired outcome matrix

| Profile | Ref | Pairs | Gains | Losses | Net | Δpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-10 | Top-8 | 1000 | 47 | 37 | 10 | +1.00 |
| Top-10+A | Top-8 | 1000 | 42 | 56 | -14 | -1.40 |
| Top-12 | Top-8 | 1000 | 54 | 31 | 23 | +2.30 |
| Top-12+A | Top-8 | 1000 | 45 | 55 | -10 | -1.00 |
| Top-16 | Top-8 | 1000 | 60 | 44 | 16 | +1.60 |
| Top-16+A | Top-8 | 400 | 6 | 27 | -21 | -5.25 |
| Top-20 | Top-8 | 1000 | 58 | 53 | 5 | +0.50 |
| Top-20+A | Top-8 | 1000 | 42 | 83 | -41 | -4.10 |
| Top-24 | Top-8 | 1000 | 48 | 74 | -26 | -2.60 |
| Top-24+A | Top-8 | 1000 | 46 | 82 | -36 | -3.60 |
| D1 | Top-8 | 1000 | 56 | 37 | 19 | +1.90 |
| D2 | Top-8 | 1000 | 54 | 39 | 15 | +1.50 |
| D3 | Top-8 | 1000 | 52 | 32 | 20 | +2.00 |
| D4 | Top-8 | 1000 | 49 | 47 | 2 | +0.20 |
| D5 | Top-8 | 1000 | 58 | 37 | 21 | +2.10 |
| D6 | Top-8 | 1000 | 40 | 41 | -1 | -0.10 |
| D7 | Top-8 | 1000 | 61 | 36 | 25 | +2.50 |
| D8 | Top-8 | 1000 | 56 | 48 | 8 | +0.80 |
| Top-10+A | Top-10 | 1000 | 37 | 61 | -24 | -2.40 |
| Top-12+A | Top-12 | 1000 | 42 | 75 | -33 | -3.30 |
| Top-16+A | Top-16 | 400 | 7 | 32 | -25 | -6.25 |
| Top-20+A | Top-20 | 1000 | 53 | 99 | -46 | -4.60 |
| Top-24+A | Top-24 | 1000 | 64 | 74 | -10 | -1.00 |

A gain changes a wrong answer in the reference to a correct one. A loss reverses that direction. We pair item and seed. Δpp measures percentage points. The last five rows compare Alpha at the same K. Top-12's net gain of 23 combines 54 gains with 31 losses. Critical workflows still need regression tests.

---

## 5.3　Reasoning and time matrix

| Profile | N | Mean | >8K | >16K | >32K | >64K | L× | Context | Time% | s/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 1000 | 547 | 13 | 2 | 0 | 0 | 0 | 0 | 7.6 | 6.23 |
| Top-10 | 1000 | 467 | 9 | 3 | 1 | 0 | 0 | 0 | 12.6 | 5.73 |
| Top-10+A | 1000 | 460 | 12 | 2 | 0 | 0 | 0 | 0 | 7.9 | 5.99 |
| Top-12 | 1000 | 529 | 14 | 5 | 1 | 0 | 2 | 0 | 19.6 | 6.63 |
| Top-12+A | 1000 | 389 | 7 | 1 | 0 | 0 | 1 | 0 | 5.4 | 5.58 |
| Top-16 | 1000 | 478 | 8 | 3 | 0 | 0 | 2 | 0 | 12.3 | 6.96 |
| Top-16+A | 400 | 86 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 2.03 |
| Top-20 | 1000 | 2579 | 23 | 10 | 8 | 8 | 9 | 8 | 77.0 | 32.23 |
| Top-20+A | 1000 | 312 | 6 | 1 | 0 | 0 | 0 | 0 | 4.2 | 6.40 |
| Top-24 | 1000 | 2568 | 18 | 14 | 9 | 8 | 13 | 7 | 79.8 | 37.44 |
| Top-24+A | 1000 | 337 | 5 | 1 | 1 | 0 | 1 | 0 | 8.3 | 7.66 |
| D1 | 1000 | 526 | 13 | 5 | 0 | 0 | 3 | 0 | 17.7 | 9.75 |
| D2 | 1000 | 419 | 10 | 1 | 0 | 0 | 0 | 0 | 3.9 | 8.06 |
| D3 | 1000 | 512 | 11 | 3 | 0 | 0 | 1 | 0 | 12.8 | 9.47 |
| D4 | 1000 | 432 | 8 | 1 | 0 | 0 | 0 | 0 | 4.2 | 8.42 |
| D5 | 1000 | 467 | 7 | 3 | 1 | 0 | 1 | 0 | 17.5 | 8.67 |
| D6 | 1000 | 507 | 10 | 3 | 1 | 0 | 2 | 0 | 15.2 | 9.50 |
| D7 | 1000 | 467 | 11 | 2 | 0 | 0 | 0 | 0 | 9.2 | 8.77 |
| D8 | 1000 | 537 | 14 | 4 | 0 | 0 | 2 | 0 | 16.4 | 10.04 |

Mean counts thinking tokens. Thresholds are strict, with 1K = 1,024. L× counts wrong or unfinished responses above 16K. Time% is the share of all response seconds above 16K. Context counts only confirmed exhaustion. Seconds per hit divides total response time including failures by correct answers. Timing includes local HTTP streaming (prefill, generation and transfer) and simulated tool handling across calls. We do not separately charge templating, input tokenization, grading, loading or scheduling.

Top-8 never exhausted context here, so this sample cannot show rescue of stock context failures. Top-12 averaged 3.3% less thinking but rose from two to five responses above 16K, using 9.2% more time. D2 averaged 23% less thinking yet cost 1.83 extra seconds per correct answer.

---

## 5.3a　Waits hidden by the median

![Mean thinking length at fixed K. Top-20 and Top-24 averaged about 4.7 times the stock length.](../figures/06.svg)

*Fig. 6 · Mean thinking length at fixed K. Top-20 and Top-24 averaged about 4.7 times the stock length.*

![Main median, P95 and P99 thinking tokens for the six finalists. Shading scales separately by column.](../figures/12.svg)

*Fig. 12 · Main median, P95 and P99 thinking tokens for the six finalists. Shading scales separately by column.*

Top-20's median was just 126 vs 131.5 for stock. Ten responses above 16K accounted for over three quarters of its time. Even P99 can miss rare costly events. We report frequency, time share and failed long responses separately because some long runs succeed.

---

## 6　Per-token expert counts

After seeing fixed results we locked the range to 8–16 without Alpha. The router keeps the first K experts for each token and layer. Its weights express preferences, with no direct measure of individual contributions to correctness.

![D7 example. A drop from 2.5% at rank 12 to 1% at 13 is 60%. Keep 12 if earlier gaps did not qualify.](../figures/03.svg)

*Fig. 3 · D7 example. A drop from 2.5% at rank 12 to 1% at 13 is 60%. Keep 12 if earlier gaps did not qualify.*

| Policy | Rule |
|---|---|
| D1 | First cumulative probability threshold |
| D2 | Next weight below a fraction of the eighth |
| D3 | K from entropy over 256 experts |
| D4 | First calibrated relative gap |
| D5 | Sample K from the D1–D4 calibration mixture, then take the top K |
| D6 | Largest positive relative gap, earliest tie |
| D7 | First relative gap of at least 20% |
| D8 | First gap above both 10% and median + 3 × 1.4826 × MAD |

D1–D4 targeted mean decode K of 12 on a separate calibration set. D5 mixes their distributions by graph type and layer without further tuning. D6–D8 have no target mean. For ranks j from 8 to 15, divide the drop from j to j+1 by weight j. Use 16 if no gap qualifies. MAD is the median absolute deviation of those eight gaps.

---

## 6.1　Observed activation

![Decode K shares including retests, weighted by executed layer-token events. Final-layer prefill can retain only output rows.](../figures/08.svg)

*Fig. 8 · Decode K shares including retests, weighted by executed layer-token events. Final-layer prefill can retain only output rows.*

| Profile | Prefill | Decode | Hits | s/hit |
| --- | ---: | ---: | ---: | ---: |
| D1 | 12.193 | 12.367 | 883 | 9.75 |
| D2 | 12.765 | 12.355 | 879 | 8.06 |
| D3 | 12.228 | 12.041 | 884 | 9.47 |
| D4 | 12.838 | 12.391 | 866 | 8.42 |
| D5 | 11.861 | 12.000 | 885 | 8.67 |
| D6 | 10.397 | 10.277 | 863 | 9.5 |
| D7 | 15.946 | 15.905 | 889 | 8.77 |
| D8 | 15.341 | 15.083 | 872 | 10.04 |

Prefill and decode report mean K including retests. Hits and time use the main set alone. Cache lookup still considers 16 slots. Multi-token prefill masks weights. Single-token graphs also skip unselected products. A one-token prefill remainder can count as decode.

D7 chose 16 on 98.70% of decode events, averaging 15.905. The random-count control D5 solved 885, only four fewer. It did not reach validation and its compute differs from D7. These results cannot disentangle adaptive choice, mean count and implementation overhead.

---

## 7　Intervening on long reasoning tails

Following the distinction between reasoning cost and success in [work on overthinking](https://arxiv.org/abs/2412.21187), we flag responses above 16,384 thinking tokens without labeling individual steps redundant. We compare natural high with high plus an 8,192-token thinking budget per call on 180 items per profile. Hit counts responses reaching the threshold on any call. It need not imply forced termination. A multibyte character can allow four extra tokens. Token and time columns show totals.

| Profile | High | Cap | Gains | Losses | Hit | High tok | Cap tok | High s | Cap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 148 | 149 | 1 | 0 | 6 | 170977 | 128185 | 1587 | 1227 |
| Top-12 | 157 | 156 | 0 | 1 | 5 | 150092 | 108044 | 1621 | 1206 |
| Top-16 | 152 | 153 | 1 | 0 | 5 | 164808 | 118258 | 2001 | 1471 |
| D2 | 158 | 159 | 1 | 0 | 4 | 182472 | 95042 | 2773 | 1574 |
| D3 | 150 | 150 | 1 | 1 | 6 | 202045 | 109590 | 3074 | 1755 |
| D7 | 154 | 155 | 1 | 0 | 4 | 281277 | 106726 | 4162 | 1765 |

![Post hoc, we identified four items with any natural response above 16K, then included all six profiles on those items.](../figures/13.svg)

*Fig. 13 · Post hoc, we identified four items with any natural response above 16K, then included all six profiles on those items.*

Correct responses rose from 919 to 922/1,080, thinking fell from 1,151,671 to 665,845 tokens and time from 15,219 to 8,998 seconds. Long responses fell from 17 to zero. Four items took 53.5% of natural time and supplied 95.2% of net savings. Both arms solved 7/24 there. The other 176 items took 7,072 vs 6,772 seconds, saving about 4.2%. This retrospective split cannot identify outliers in advance.

The budget arm used a separate library with a fix for passing the prefilled thinking marker. The natural arm retained its original path. One D2 gain did not reach the cap. Implementation differences prevent attributing every flip to truncation.

---

## 7.1　What the time savings cost

![Change in correct answers on 180 matched items per profile, budget minus natural.](../figures/14.svg)

*Fig. 14 · Change in correct answers on 180 matched items per profile, budget minus natural.*

![Total response time saved on the same items as a fraction of natural time.](../figures/15.svg)

*Fig. 15 · Total response time saved on the same items as a fraction of natural time.*

Top-12 saved about 415 seconds at a cost of one correct answer. D7 saved the most time here. A deadline may justify a budget, but the next section shows the potential cost on difficult cases.

---

## 7.2　Historical cases and held-out budgets

We intentionally sampled two incomplete, two long incorrect and two long correct cases to reproduce extremes. Each profile and strategy sees six.

| Profile | High | Cap | Gains | Losses | Hit | High tok | Cap tok | High s | Cap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 4 | 3 | 0 | 1 | 3 | 127556 | 39245 | 1057 | 338 |
| Top-12 | 3 | 2 | 0 | 1 | 5 | 175726 | 42939 | 1654 | 395 |
| Top-16 | 4 | 3 | 0 | 1 | 3 | 312557 | 33060 | 3357 | 349 |
| D2 | 4 | 4 | 1 | 1 | 2 | 58226 | 30827 | 797 | 427 |
| D3 | 4 | 2 | 0 | 2 | 4 | 201561 | 38604 | 2881 | 515 |
| D7 | 5 | 2 | 0 | 3 | 4 | 138240 | 40167 | 1924 | 561 |

Historical accuracy fell from 24 to 16/36, with one gain and nine losses. One natural Top-16 response exhausted context after about 47 minutes. D7 and D2 solved that case after long reasoning. This sample cannot estimate everyday prevalence.

### Held-out set, 200 items per profile per strategy

| Profile | High | Cap | Gains | Losses | Hit | High tok | Cap tok | High s | Cap s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 176 | 175 | 0 | 1 | 1 | 72450 | 66853 | 788 | 730 |
| Top-12 | 181 | 181 | 0 | 0 | 0 | 65479 | 64023 | 836 | 809 |
| Top-16 | 180 | 180 | 0 | 0 | 0 | 47773 | 47455 | 772 | 762 |
| D2 | 168 | 168 | 0 | 0 | 0 | 51686 | 51658 | 1000 | 1001 |
| D3 | 176 | 176 | 0 | 0 | 0 | 49827 | 50052 | 976 | 983 |
| D7 | 183 | 183 | 0 | 0 | 0 | 51393 | 51393 | 991 | 976 |

Held-out results moved from 1,064 to 1,063/1,200 with only about 1.9% less time. No natural response exceeded 16K. Tail prevalence affects the value of intervention. There is insufficient evidence for a universal optimum of 8,192.

---

## 8　Held-out validation

![Natural accuracy in the main and held-out sets. Compare profiles within columns because the items differ.](../figures/16.svg)

*Fig. 16 · Natural accuracy in the main and held-out sets. Compare profiles within columns because the items differ.*

| Profile | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 13 | 17 | 20 | 20 | 18 | 15 | 18 | 18 | 18 | 19 |
| Top-12 | 14 | 16 | 20 | 20 | 19 | 18 | 18 | 18 | 19 | 19 |
| Top-16 | 14 | 17 | 18 | 20 | 20 | 18 | 18 | 18 | 19 | 18 |
| D2 | 14 | 16 | 18 | 18 | 16 | 16 | 18 | 17 | 18 | 17 |
| D3 | 13 | 18 | 18 | 19 | 19 | 17 | 17 | 17 | 18 | 20 |
| D7 | 13 | 18 | 19 | 20 | 18 | 19 | 18 | 19 | 19 | 20 |

Each held-out domain has 20 items, split 8/6/4/2 across tiers. Each moves its domain by five percentage points. General knowledge supplied four of D7's seven net gains. Top-12's main advantage in code understanding did not repeat. General knowledge went from a deficit to a lead.

Holding out items does not establish external replication. Main logic tasks used several BIG-bench categories. Held-out logic used MMLU, and math shifted from mixed to single-source. Sampling and source shifts can both change rankings. In family B below, five profiles never reached the cap and had no correctness flips. Resampling yields [0,0] and p = 1 provides no directional information. This cannot establish equivalence.

---

## 8.1　Strength of evidence

![Natural differences from Top-8 in percentage points. Lines show unadjusted paired 95% intervals.](../figures/17.svg)

*Fig. 17 · Natural differences from Top-8 in percentage points. Lines show unadjusted paired 95% intervals.*

| Profile | Family | Gains | Losses | Δpp | 95% CI | p | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D7 | P | 14 | 7 | 3.5 | [-0.0125, 7.5] | 0.0946 | 0.0946 |
| D7 | S | 14 | 7 | 3.5 | [-0.0125, 7.5] | 0.0946 | 0.4731 |
| Top-12 | S | 11 | 6 | 2.5 | [-1, 6] | 0.1662 | 0.6646 |
| D2 | S | 10 | 18 | -4.0 | [-9, 1] | 0.9564 | 1.0000 |
| D3 | S | 10 | 10 | 0.0 | [-3.5, 3.5] | 0.5881 | 1.0000 |
| Top-16 | S | 13 | 9 | 2.0 | [-2, 6] | 0.2617 | 0.7852 |
| Top-8 | B | 0 | 1 | -0.5 | [-1.5, 0] | 1.0000 | 1.0000 |
| D7 | B | 0 | 0 | 0.0 | [0, 0] | 1.0000 | 1.0000 |
| Top-12 | B | 0 | 0 | 0.0 | [0, 0] | 1.0000 | 1.0000 |
| D2 | B | 0 | 0 | 0.0 | [0, 0] | 1.0000 | 1.0000 |
| D3 | B | 0 | 0 | 0.0 | [0, 0] | 1.0000 | 1.0000 |
| Top-16 | B | 0 | 0 | 0.0 | [0, 0] | 1.0000 | 1.0000 |

P is the locked D7 comparison. S compares five natural profiles with stock. B compares each budget arm with its own natural arm. We used 2,000 paired percentile bootstrap draws stratified by domain and tier. Exact one-sided McNemar tests assess improvement, with Holm correction within each family. P and the D7 row of S reuse the same observations.

D7 gained 14 and lost seven, a net +3.5 percentage points. Finite resampling and interpolation put the lower limit just below zero. Sorted archival table 5.2 gives −0.5 pp instead. See [methods](../methodology/README.md). Neither the primary nor adjusted secondary comparisons reached 0.05. Equivalence remains unproven. Related tasks and shared sources limit inference.

---

## 9　Long-input pressure and deployment

| Profile | Core | Work | Held | Stability | Speed | Know | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-8 | 84.8 | 89.2 | 88.0 | 93.5 | 100.0 | 84.0 | 89.10 |
| D7 | 90.5 | 89.0 | 91.5 | 92.0 | 71.1 | 85.5 | 88.43 |
| Top-12 | 89.8 | 90.8 | 90.5 | 90.9 | 94.0 | 82.5 | 90.33 |
| D2 | 88.2 | 90.2 | 84.0 | 91.5 | 77.3 | 82.5 | 86.90 |
| D3 | 90.0 | 89.2 | 88.0 | 93.0 | 65.8 | 83.5 | 87.15 |
| Top-16 | 90.8 | 88.0 | 90.0 | 91.4 | 89.5 | 82.5 | 89.61 |

We locked selection rules before opening validation and filled seats afterward. Weights in column order were 30%, 20%, 20%, 15%, 10%, 5% using unrounded values. Stock was mandatory. Top-12 won overall, leaving Top-16 as the only other fixed candidate. Failed long runs and tail time favored D2 for efficiency. Stability = 1 − (Changed/100 + L×/1000)/2. Speed = lowest seconds per hit among six divided by the profile's value.

| Profile | 1K | 128K | 252K | Total |
| --- | ---: | ---: | ---: | ---: |
| Top-8 | 5 | 6 | 6 | 17 |
| Top-12 | 5 | 6 | 6 | 17 |
| Top-16 | 5 | 6 | 6 | 17 |
| D2 | 6 | 6 | 6 | 18 |

![Mean seconds per response over six families reused across lengths, covering retrieval, multi-hop and conditional integration.](../figures/18.svg)

*Fig. 18 · Mean seconds per response over six families reused across lengths, covering retrieval, multi-hop and conditional integration.*

All three errors involved one 1K multi-hop item. Top-8 included the correct number but failed formatting. Top-12 and Top-16 returned different numbers. Original grades stand. The 128K and 252K cells total 48/48. At 252K only 4,096 tokens remain for generation. D2 solved all stress items yet lost eight held-out items vs stock. This small check cannot rule out degradation or define an ideal agent context. See [RULER](https://arxiv.org/abs/2404.06654).

---

## 10　Limitations, reanalysis and conclusions

### Timing sensitivity

| Profile | Flagged | All s | Unflagged s |
| --- | ---: | ---: | ---: |
| D5 | 1 | 7.2 | 7.17 |
| Top-10+A | 18 | 4.81 | 4.84 |
| Top-16+A | 12 | 1.73 | 1.72 |
| Top-24 | 15 | 32.25 | 32.63 |

Profiles overlapping background compilation are shown including retests. Only aggregate flags are available. Removing flagged records changes item mix, so these differences cannot isolate compilation effects. We retain all response times. Sequential execution, caching and other load may affect timing. Eight controller halts included planned transitions and fault recovery. Downtime is excluded.

### Reproduction scope

The [reanalysis guide](../reproduction/README.md) covers numerical checks. The [replay kit](../replay/README.md) reconstructs tasks and the Qwen schedule and includes engine patches. Private reasoning and answers remain unavailable for independent regrading. Semantic overlap and training contamination remain possible. One quantized model and host cannot represent the Qwen family.

### Conclusion

Moving from eight to twelve experts improved observed main accuracy at about 496 extra seconds per thousand items. Validation gained five solves in about 48 extra seconds. The direction is consistent but the estimate remains imprecise. Try natural Top-12 locally while retaining stock as a fallback. A useful next comparison would match actual expert usage across fixed and adaptive policies and test on new items.

---

## 11　Could wider routing make thinking harder to end?

### A clue from another model

After the main benchmark, the author watched karminski-牙醫’s Bilibili video 《谁是 Flash 真神? 12 款国产模型横评, 现场给模型动手术!》. The reproduction and layer interventions on DeepSeek-V4.1-Flash-1214 inspired the following hypothesis.

In [karminski's technical account](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov), changing routing bias or disabling suspect experts rescued 0/5 cases. Removing an upstream feature direction after layer 15 rescued 5/5. This motivates separating triggers from amplifiers. The reported behavior was off-topic output. It provides no evidence of a shared cause with Qwen4 loops.

### Retrospective evidence

Across 1,000 main items per uncalibrated fixed profile, Top-8, 10, 12 and 16 never exhausted context. Top-20 did so eight times and Top-24 seven, totaling 15 responses on 14 distinct items. Among these 15, median repetition was **0%** at the start and **98.77%** at the end. One repeatedly included the correct option during reasoning yet submitted no answer. The grade stands.

For each response take the first and last 8,192 Unicode code points. Slide a 64-code-point window by one, yielding 8,129 segments per end. Compute one minus the number of distinct segments divided by 8,129 and take separate medians. Public metrics verify exhaustion counts. Repetition cannot be independently recomputed without the withheld text. We sampled no normal controls for this analysis and cannot infer typical prevalence.

### Hypothesis to test

Higher K might introduce unusual expert combinations for certain prefixes or amplify an upstream signal, favoring repetition over ending reasoning. We lack token-level expert IDs for these cases.

A future study could replay a fixed prefix before looping, track expert identities, weighted outputs and stop probabilities by layer, then replace suspect experts at constant K. Controls matched on routing weight and upstream interventions before and after loop onset, with checks on ordinary items, could separate triggers, sustaining effects and correlates. We have not run these experiments.
---

## Supplement A · Four profiles on the same questions

**ASTRA solved 956 main items. Top-12 solved 23 more than stock, 34 more than LUNA and 69 fewer than ASTRA.** Excluding simulated tool tasks left the ordering unchanged.

| Set | Items | LUNA | ASTRA | Top-8 stock | Top-12 |
|---|---:|---:|---:|---:|---:|
| Main | 1,000 | 85.3% | 95.6% | 86.4% | 88.7% |
| Main excluding C9 | 900 | 85.8% | 95.4% | 86.4% | 88.0% |
| Original holdout | 200 | 86.0% | 96.5% | 88.0% | 90.5% |
| Holdout excluding C9 | 180 | 87.2% | 97.2% | 87.8% | 90.0% |

*Table A1 · Accuracy. In column order the main counts were 853, 956, 864 and 887. The original holdout counts were 172, 193, 176 and 181. We report these sets separately. The holdout had already been opened, so it cannot serve as a new blind test.*

### Comparison design

We added this descriptive comparison after the main study. LUNA and ASTRA used Codex model IDs `gpt-6-luna` and `gpt-6.3-astra`, both at high effort. We reused the first natural high responses from fixed Top-8 and Top-12 on Qwen4, both without Alpha. We matched task text, difficulty mix and grading rules. We compare accuracy only.

Each new model received a separate temporary conversation per item, with at most three conversations running concurrently. We prohibited searches, code execution and external tools during answering. C9 used simulated text replies from the original protocol. Code ran in network-disabled containers only after submission. An interruption required reissuing three unfinished tasks. We retained one completed answer per task without selecting by score. The event log for 2,400 submissions and 2,730 turns showed no tool calls. All grades matched on recheck, including 376 code submissions.

System instructions, sampling, reasoning resources and context handling could differ. The task reconstruction method was public. Prior exposure cannot be ruled out. These results do not establish performance for other releases, hardware speed or effects of retrieval.

### Paired results

On the main set, Top-8 solved 77 items that LUNA missed and missed 66 that LUNA solved. The corresponding counts for Top-12 versus LUNA were 92 and 58. For ASTRA versus Top-12 they were 74 and 5. Similar scores can conceal different failure patterns.

| Main tier | Items | LUNA | ASTRA | Top-8 | Top-12 |
|---|---:|---:|---:|---:|---:|
| L0 | 400 | 359 | 384 | 363 | 365 |
| L1 | 300 | 253 | 288 | 252 | 263 |
| L2 | 200 | 161 | 188 | 166 | 175 |
| L3 | 100 | 80 | 96 | 83 | 84 |

*Table A2 · Correct counts by original difficulty tier.*

[Four-way grades](../results/closed_book.csv) · [Offline checks](../reproduction/closed_book.py) · [Audit data](../results/common_misses.csv)

---

## Supplement B · Where did four extra experts help?

| Main domain | LUNA | ASTRA | Top-8 | Top-12 | Gains | Losses |
|---|---:|---:|---:|---:|---:|---:|
| C1 Code generation | 82 | 87 | 82 | 82 | 4 | 4 |
| C2 Code comprehension and repair | 76 | 95 | 78 | 85 | 11 | 4 |
| C3 Mathematics | 89 | 96 | 86 | 93 | 7 | 0 |
| C4 Logic | 93 | 99 | 96 | 96 | 2 | 2 |
| C5 Science | 87 | 94 | 84 | 87 | 6 | 3 |
| C6 General knowledge | 87 | 91 | 84 | 78 | 3 | 9 |
| C7 Traditional Chinese | 89 | 97 | 91 | 90 | 1 | 2 |
| C8 Instruction following | 82 | 100 | 79 | 83 | 10 | 6 |
| C9 Simulated tools and agents | 81 | 97 | 86 | 95 | 9 | 0 |
| C10 Data and long text | 87 | 100 | 98 | 98 | 1 | 1 |
| Total | 853 | 956 | 864 | 887 | 54 | 31 |

*Table B1 · Correct out of 100 per domain. Gains count items Top-12 solved and Top-8 missed. Losses count the reverse. C10 excludes the long-input stress tests in §9.*

### Could retrieval recover the knowledge losses?

Moving from Top-8 to Top-12 improved five domains, tied three and lowered two. Simulated tools gained nine solves, and code comprehension and mathematics each gained seven. General knowledge lost six and Traditional Chinese lost one. **The nine knowledge items that flipped from correct to wrong are a useful starting point for a retrieval study.** Missing verifiable facts might be supplied externally. Reading the evidence and following instructions would still be necessary.

General knowledge moved the other way on the original holdout, from 15/20 to 18/20. Both profiles scored 18/20 in Traditional Chinese. Each domain had only 20 items. Neither a general decline in knowledge nor recovery through retrieval has been established.

### Why feature Top-12?

Fixed K makes the change from stock easy to interpret. D7 solved two more items than Top-12 on each set. Retests give no clear indication of lower consistency for D7. With two additional seeds on each of 100 items, D7 and Top-12 both flipped correctness 24 times in 200 comparisons with the first response, affecting 16 and 18 items respectively. Stock flipped 21 times on 13 items. These counts describe grade flips only and cannot establish equal stability.

---

## Supplement C · Auditing 27 shared misses

Six Qwen4 profiles (Top-8, Top-12, Top-16, D2, D3, D7) and the two hosted models **all scored zero on 27 of the 1,000 main items**. The four headline profiles alone shared 33 misses. We audited the eight-way intersection only. The six additional main items and five shared holdout misses were outside this audit.

We reviewed one exact-answer item, 13 multiple-choice items and 13 coding items. We traced the frozen sources, option order, keys or test code and reproduced all 216 original grades. We found no local key remapping or scoring implementation error in this sample. IDs below refer to the public item column. Agreement among models cannot establish a correct answer.

### Four contradictions checkable from the task

| ID | Finding |
|---|---|
| 173 | The loop condition never changes. All eight identified nontermination. The key expects 6. |
| 318 | Negative 25 minus negative 11 is −14. All eight chose −14. The key gives +14. |
| 1063 | Rising from R to 2R gives v² = GM/R. The task asks for speed but the key gives speed squared. |
| 1300 | With up/down odds of 1/3, the chance of ever reaching +5 is (1/3)⁵, about 0.00412. No option fits. |

### Ten choices left unresolved

| ID | Reason for withholding judgment |
|---|---|
| 31 | The permafrost clue raises a question about the keyed biome classification. |
| 53 | The historical period, concepts of heredity and terminology need disambiguation. |
| 68 | The question leaves room for disagreement about pooling views across theorists. |
| 221 | The same firms can operate across both national borders and media categories. |
| 229 | The anchor for “later” is unclear. From the stated present we get Dec 31. The key gives Dec 30, the starting date. |
| 317 | The comparison of particle penetration lacks medium and energy conditions. |
| 967 | Several inferences fit the passage. The most direct one is debatable. |
| 1193 | The age calculation depends on decay constants, branching and approximations. |
| 1388 | Substitution of about 0.31 gives roughly 74 days, between 72 and 76. Rounding is unspecified. |
| 1392 | Attributing the argument to its author requires checking the original passage. |

---

## Supplement D · Why did the programs fail?

All 13 MBPP+ reference implementations passed their respective suites. All 104 model submissions failed the full suites, although **102 passed all three displayed examples**. We also ran individual cases in isolation from the host to identify failures shared by all eight submissions. Passing the examples alone cannot establish correctness.

| ID | Shared / total | Test behavior or conflict |
|---|---:|---|
| 314 | 9/112 | The prompt asks to remove all whitespace. Tests retain tabs and newlines. |
| 1197 | 2/111 | Flipping only interior bits should leave integer 1 intact. The test expects 3. |
| 92 | 58/113 | Runs of capitals are split using nonoverlapping pairs. |
| 268 | 100/115 | Malformed or concatenated dates require partial rewriting. |
| 930 | 20/106 | A suffix pattern matches inside words. The repair stub hints at this behavior. |
| 931 | 90/110 | Two capital-P words must occur in one string. No match requires a specific null result. |
| 1048 | 100/113 | Empty segments from repeated underscores must retain underscores. |
| 1119 | 8/107 | Only integers count, even when a smaller floating-point value exists. |
| 1147 | 8/121 | Unmatched parentheses must be tolerated. |
| 1228 | 1/114 | A zero denominator requires positive infinity. |
| 1306 | 4/113 | Noncontiguous ordered subsequences count as matches. |
| 1313 | 13/108 | Noninteger factorial inputs are scored by the reference implementation’s branches. |
| 1364 | 58/103 | Negative indices require a fixed value. Top-12 and D2 also use an incorrect recurrence and fail all three displayed examples. |

*Table D1 · The first two cases show conflicts, the next ten rely on rules incompletely stated in prose, and the last combines a specification gap and model errors. Numerators count tests failed by all eight, including exceptions. Item 1197 also includes a Boolean edge case.*

### Does this change the comparison?

Separately, 16 of 104 multiple-choice responses across four items violated the single-letter rule, four on item 1300. Format errors can coexist with task defects. The evidence supports neither treating every shared miss as a capability failure nor granting blanket credit.

We retain the original scores. As a sensitivity check only, omitting items 173, 318, 1063, 1300, 314 and 1197 leaves 994 items. Accuracy becomes **85.81%, 96.18%, 86.92% and 89.24%** for LUNA, ASTRA, Top-8 and Top-12. Removing shared zeros necessarily preserves correct counts and paired gains and losses. This outcome-selected audit cannot estimate the error rate of the full benchmark.

[References](references.bib) · [Limitations](../limitations.md) · [All matrices](../results/matrices/) · [Home](../README.md)

SWI-MIN　·　AI-assisted analysis, writing and review. No external peer review.
