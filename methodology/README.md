# Methods and decision rules

[繁體中文](README.zh-TW.md) · [Paper](../paper/paper.md) · [Data dictionary](../reproduction/README.md)

## What stayed fixed

One Unsloth [GGUF release](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad), [two shard checksums](../results/weights.json), research runtime based on llama.cpp d5805a310531ead22814f7be4c148252bb0bcb4b. See paper §2 and [settings](../results/config.json). Forty routed layers use a RAM-backed expert store with 5,632 MiB of GPU cache, CPU share set to zero, token embedding override on CPU, all eligible layers offloaded and automatic fitting disabled. This setting does not measure CPU vs GPU placement. No speculative or concurrent requests are part of the comparison.

## Routing

For sorted softmax weights w, let S(k) be the sum of the first k. The first K coefficients are wᵢ/S(K), or wᵢ/S(8) with +A. Others are zero. The early references are collected in [the bibliography](../paper/references.bib). The equations below document this implementation.

To choose the dynamic bounds, treat stock as eligible. A complete alternative needs accuracy within two percentage points of stock or better, generated tokens per correct at most 110% of stock, and improvement on at least one of the two measures. Within each Alpha branch compare runs of adjacent eligible tested settings by peak accuracy, then length, then lower upper bound and preference for no Alpha. The chosen range was 8–16 inclusive without Alpha. Intermediate integer counts are allowed.

The [calibration table](../results/calibration.json) has zero-based rows 0–39 for prefill and 40–79 for decode. Each row has 32 entries. Entry 26 is the threshold t, entries 27 and 28 are entropy mean and population standard deviation. D1–D4 use 16 steps of bisection to approach mean decode K = 12 on a separate pilot. Thresholds are global per rule. The search spans [0,1] except D3, which uses [−8,8]. The target is a pilot average, never a per-token quota.

- **D1** takes the first k ≥ 8 with S(k) ≥ t. **D2** stops at the first k ≥ 8 where wₖ₊₁ < t w₈.
- **D3** uses entropy H of the 256-expert distribution in nats. Round down 12.5 + t + 2(H − mean)/max(0.02, sd), then clamp to [8,16].
- **D4** takes the first relative gap ≥ t. **D5** samples K using the equal mixture of four pilot histograms per layer and graph type. Entries 0–24 store the CDF indexed by k. It retains the highest-ranked experts. There is no matched-mean control for D7.
- Let gⱼ = max(0, wⱼ − wⱼ₊₁) / max(wⱼ, 10⁻³⁰) for j = 8…15. **D6** chooses the first maximum positive gap. **D7** takes the first g ≥ 0.20. **D8** takes the first g > max(0.10, median(g) + 3 × 1.4826 × MAD(g)). All unfulfilled stopping rules return 16.
- Multi-token prefill masks weights and can prune final-layer rows. Single-token graphs skip products for dropped experts. Cache lookup still considers 16 slots. Execution-event frequencies include main and repeated trials, weighted by executed layer rows. Calibration metering differs from production costs.

## Sampling, task construction and grading

See [source counts](../results/sources.csv) and [source metadata](../results/sources.json). Main and held-out items have equal domain weights. The 180-item reasoning set uses uneven domain counts with 37/50/59/34 items at L0–L3. The historical set deliberately enriches failures. Pressure tasks use two families each of retrieval, multi-hop and conditional integration, with varying filler. Adjacent lengths share families.

Main profiles run in blocks of 20, stock first in the fixed stage. Other fixed profiles are shuffled per block. Dynamic comparisons reuse the stock answers. D6–D8 form a separate shuffled supplement after D1–D5. Order and implementation may affect timing.

Code answers run in isolated Python tests with a 12-second execution limit. Choice and exact-text checks compare stripped text. Numeric checks parse the final answer. JSON checks reject repeated keys. The offline tool protocol tests structured calls, clarification or receipt handling, with at most six turns. Only normal completion with a passing grade counts. Context exhaustion requires a truncated limit with prompt + generated = 262,144. Missing answers are separate. Stream time and simulated tool processing are summed. No hidden-response text is included.

## Which profiles continued

These are study-specific screening rules. Confirmation items remain outside the main score.

- E1 checks a deficit of at least 20/400 basic items and another 5/100 on follow-up. The one-sided test uses the initial basic results.
- E2 triggers a domain check for a deficit ≥6/40 or at least two losses in a subcategory. Withdrawal requires ≥6 initial deficit, positive further deficit and ≥10 combined over 100. Test the pooled pairs for deterioration. E1 and E2 apply Holm separately by stage and family at 0.05. Untriggered domain tests count as p = 1. The fixed E2 family has 100 entries. Top-16+A lost 18 and gained two vs stock across 100 C6 pairs.
- E3/E4 screen basic blocks. In 20, trigger at 16 above 16K, ten above 32K, six wrong above 16K or five incomplete. In 100, trigger at 30 above 16K with ≥20 excess over stock, or ten incomplete with ≥5 excess. A new 20 must meet the corresponding count (16/10/6/5 or 6/2) and exceed stock by ≥4 for reasoning or ≥1 for incomplete. No such withdrawals occurred.
- The six follow-ups came from interim review. Beyond the E2 withdrawal we set aside Top-20/24 with and without Alpha, Top-10+A, Top-12+A, D4, D6 and D8. D5 was control only. D1 and Top-10 were also omitted from the final shortlist. These choices do not establish inferiority.

## Validation and pressure selection

We used paired discordances and a one-sided exact binomial tail at 0.5 for improvement. P contains only D7 vs stock. S contains all five natural alternatives vs stock. B contains the six within-profile budget contrasts. Apply Holm separately. The [validation record](../results/validation.json) follows response order within tier and domain. Bootstrap 2,000 times with NumPy default_rng(20261226) and take linear 2.5/97.5 percentiles. [Archived 5.2 tables](../results/matrices/tables-5/5.2.csv) use original ID-sorted order, so finite bootstrap endpoints vary. For D7 the archival lower endpoint is −0.5 pp vs −0.0125 in the locked validation output used in the paper. Both span zero. The resampling order does not change the exact test.

The pressure decision combines main core, work, held-out natural accuracy, stability, speed and main knowledge with weights 30/20/20/15/10/5. Core averages C2/4/8/9, work C1/3/7/10 and knowledge C5/6. See §9 for stability and speed. Retain stock, the top composite alternative (tie by core), then the remaining fixed candidate with highest C10 (tie by composite), then the lowest count of wrong long runs, breaking ties by lower tail time share, seconds per correct, then higher composite. Codes break remaining ties lexically. [Decision values](../results/selection.json) depend on held-out outcomes. Further claims for these profiles require fresh validation.
