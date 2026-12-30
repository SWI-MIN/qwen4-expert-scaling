# Limits on interpretation

[繁體中文](limitations.zh-TW.md) · [Full report](paper/paper.md)

1. One quantized checkpoint, one host and a modified runtime. The timing includes the cost of this routing implementation. Extra active experts are not a hardware-independent speedup.
2. We sampled and adapted tasks. Tiers proxy difficulty. Tool results are simulated. No online retrieval, factual hallucination rate or real repository completion rate is measured. Some sources differ across splits. Similar items and training overlap cannot be excluded.
3. Adaptive additions and omissions limit interpretation. Only six profiles entered held-out validation. The primary test was fixed before opening that set. Selecting pressure profiles used held-out results. Selective follow-up and small domain counts make rankings uncertain.
4. The budget arm differs in sampler handling. Rare prompts dominate average savings. The four-item split and text repetition audit are retrospective. Repetition was measured only among context failures, without causal routing traces. Long-input results use six related families with limited generation headroom.
5. Only metric-level reanalysis is possible. No prompt, answer, private reasoning, original identifiers or backend is included. You cannot regrade outputs, replay individual runs or recompute the text statistic. AI-assisted internal review is not independent external peer review.
