# Can More Experts Make Qwen4 Smarter and Faster?

[繁體中文](README.zh-TW.md) · [Paper](paper/paper.md) · [PDF](paper/paper.pdf) · [Methods](methodology/README.md) · [Reproduce the analysis](reproduction/README.md) · [Limitations](limitations.md) · [Rebuild tasks and rerun inference](replay/README.md)

**Top-12 solved 23 more of the same 1,000 items than Top-8. It took about eight extra minutes.** On one RTX 5080 with Qwen4-35B-A3B UD-IQ4_XS, shorter reasoning did not guarantee shorter waits. For example, D2 cut average reasoning by 23% but raised seconds per correct answer from 6.23 to 8.06.

We tested 11 fixed settings and eight per-token policies using one 256K slot. The 30,444 recorded responses include paired comparisons, additional checks, failures and retests. The six profiles below received a held-out check with natural high reasoning.

| Profile | Main / 1,000 | Held out / 200 | Main seconds per correct | Main >16K thinking |
|---|---:|---:|---:|---:|
| Top-8 | 864 | 176 | 6.23 | 2 |
| Top-12 | 887 | 181 | 6.63 | 5 |
| Top-16 | 880 | 180 | 6.96 | 3 |
| D2 | 879 | 168 | 8.06 | 1 |
| D3 | 884 | 176 | 9.47 | 3 |
| D7 | 889 | 183 | 8.77 | 2 |

**What I would try locally.** Top-12 without Alpha for general work, with Top-8 available when latency matters. D7 led on both sets but used 16 experts on 98.70% of decode events including retests. Its held-out gain over Top-8 was 3.5 percentage points (paired 95% interval −0.0125 to +7.5, one-sided p = 0.0946). We cannot conclude superiority.

![Changes by domain vs stock](figures/10.svg)

Gray gives baseline accuracy (%). Colors and signed values show changes in percentage points across eight selected profiles. Columns group code understanding, logic, instructions, tools, then generation, math, Traditional Chinese, documents, then science and knowledge. [All 19 profiles](figures/09.svg) · [Pairwise gains and losses](results/matrices/tables-23/5.2.csv)

## Closed-book supplement · Four-way accuracy

On the same 1,000 tasks, Top-12 solved 34 more than LUNA and 69 fewer than ASTRA. Relative to Top-8, it lost six net solves in general knowledge and one in Traditional Chinese. General knowledge gained three on the original holdout. Retrieval was not tested.

| Set | Items | LUNA | ASTRA | Top-8 stock | Top-12 |
|---|---:|---:|---:|---:|---:|
| Main | 1,000 | 85.3% | 95.6% | 86.4% | 88.7% |
| Main excluding C9 | 900 | 85.8% | 95.4% | 86.4% | 88.0% |
| Original holdout | 200 | 86.0% | 96.5% | 88.0% | 90.5% |
| Holdout excluding C9 | 180 | 87.2% | 97.2% | 87.8% | 90.0% |

C9 used simulated text replies. No external tools assisted answering. Each hosted model used one fresh conversation per item at high effort. System prompts, sampling and reasoning resources may differ. The original holdout had been opened. Six of 27 misses shared by eight profiles showed a verifiable key, option or test conflict. Grades are unchanged.

[Supplements A–D](paper/paper.md) · [PDF pp. 22–25](paper/paper.pdf#page=22) · [Item grades](results/closed_book.csv) · [27-item audit](results/common_misses.csv)

## Three findings worth checking

- Alpha lowered accuracy in all five same-K pairs here. Top-16+A withdrew after basic checks, so only 400 items are comparable for that pair.
- An 8,192-token reasoning budget saved 40.9% of response time in a 180-item set across six profiles. Four items accounted for 95.2% of the net saving. On six deliberately difficult historical cases, solves fell from 24 to 16 out of 36.
- All 48 long-input responses at 128K and 252K passed, on only six shared task families. Section 11 presents a hypothesis about repetition in context failures at higher K.

**Keywords**　Qwen4-35B-A3B · Mixture of Experts (MoE) · inference-time expert scaling · fixed and dynamic Top-K routing · Token Alpha · reasoning budget · overthinking · long-context inference

**繁體中文關鍵字**　本地大語言模型 · 混合專家模型 · 啟用專家數量 · 固定與動態專家路由 · 思考預算 · 過度思考（雷霆大思考） · 長上下文推論

[18 figures](figures/) · [Trial metrics](results/trials.csv) · [Full matrices](results/matrices/) · [References](paper/references.bib) · [Citation](CITATION.cff) · [Rights](RIGHTS.md) · [Release notes](CHANGELOG.md)

A single-machine technical report with AI-assisted analysis and review. No external peer review. The kit supports offline reanalysis and new runs. Rebuilding links trial IDs to tasks and seeds. Original responses, reasoning, weights and binaries are excluded. Original software uses [noncommercial MIT-NC](LICENSE-CODE.md).
