# Limits on interpretation

[繁體中文](limitations.zh-TW.md) · [Full report](paper/paper.md)

1. One quantized checkpoint, one host and a modified runtime. The timing includes the cost of this routing implementation. Extra active experts are not a hardware-independent speedup.
2. We sampled and adapted tasks. Tiers proxy difficulty. Tool results are simulated. No online retrieval, factual hallucination rate or real repository completion rate is measured. Some sources differ across splits. Similar items and training overlap cannot be excluded.
3. Adaptive additions and omissions limit interpretation. Only six profiles entered held-out validation. The primary test was fixed before opening that set. Selecting pressure profiles used held-out results. Selective follow-up and small domain counts make rankings uncertain.
4. The budget arm differs in sampler handling. Rare prompts dominate average savings. The four-item split and text repetition audit are retrospective. Repetition was measured only among context failures, without causal routing traces. Long-input results use six related families with limited generation headroom.
5. The v1.1 [replay kit](replay/README.md) reconstructs tasks and reruns the published schedule. Without the original responses or reasoning, independent regrading and text-repetition checks remain unavailable. Fresh outputs and timing may differ. AI-assisted internal review is not external peer review.
6. The v1.2 comparison matches task text and graders. System prompts, sampling and reasoning resources could differ. The original holdout had already been opened. The 27 items were selected for eight-way failure, so their audit cannot estimate overall defect rates. Retrieval, cross-model speed and hosted-model retest consistency were not evaluated.
