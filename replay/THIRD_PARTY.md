# Sources and third-party terms · 第三方來源與條款

Only SWI-MIN's contributions fall under [MIT-NC](../LICENSE-CODE.md). Existing llama.cpp lines in the patches remain under the [original MIT notice](engine/LICENSE.llama.cpp), copyright 2023–2026 The ggml authors. The patches modify expert normalization, routing and reasoning-budget initialization against [b13683 source](https://github.com/ggml-org/llama.cpp/tree/d5805a310531ead22814f7be4c148252bb0bcb4b). Preserve that notice with copies. No upstream checkout or built library is bundled.

Review each upstream source before downloading, running or sharing derivatives. The recorded dataset card labels below aid identification. Individual tasks or source collections may have additional terms. [Source manifest](../results/sources.json) lists pinned revisions and hashes. The unused ifdata entry is skipped.

| Source | Card label | Use |
|---|---|---|
| [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) · [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus) | Apache-2.0 | Code tasks and functional checks |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | MIT | Arithmetic |
| [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | Apache-2.0 | Offline tool simulation |
| [BIG-bench](https://huggingface.co/datasets/tasksource/bigbench) | Apache-2.0 | Reasoning |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) · [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | MIT | Multiple choice |
| [TMMLU+](https://huggingface.co/datasets/ikala/tmmluplus) | MIT | Traditional Chinese |

Users supply the [GGUF checkpoint](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad), [server and CUDA runtime](https://github.com/ggml-org/llama.cpp/releases/tag/b13683), [Python container](https://hub.docker.com/_/python), [NumPy](https://pypi.org/project/numpy/2.2.6/) and [PyArrow](https://pypi.org/project/pyarrow/20.0.0/). Retain their respective notices. The Docker recipe is for a local judge. It grants no distribution rights to its base image or dependencies.

只有 SWI-MIN 的原創部分採本專案 MIT-NC。補丁所含上游程式保留原 MIT 聲明。上表記錄題源頁標籤，各題及原始集合可能另有條款。下載、執行與散布前應核對來源條款。模型、執行環境、映像與套件由使用者取得，重建腳本沒有授予散布這些素材的權利。
