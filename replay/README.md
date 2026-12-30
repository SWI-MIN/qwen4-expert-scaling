# Replay the Qwen4 expert-scaling experiment

[繁體中文](README.zh-TW.md) · [Methods](../methodology/README.md) · [Offline statistics](../reproduction/README.md) · [MIT-NC](../LICENSE-CODE.md) · [Third-party terms](THIRD_PARTY.md)

To check the paper's numbers without a GPU, use the offline statistics link. To reproduce which tasks were asked, stop after step 1. Only step 3 sends model requests. Review the source terms first.

This kit reconstructs the **published v0.5 revision 3 cohort**. It fixes the original adaptive choices, confirmations, withdrawals, repeats, six finalists and four pressure profiles. It does not rerank profiles from new answers. The pilot is used to reconstruct exclusions and historical cases. It is not a new pilot or a fresh blind validation.

## 1. Rebuild tasks and audit order

Use Linux x86-64, Git, curl, uv and CPython 3.12 (reference 3.12.3, assertions on). Use a new owner-only directory outside the checkout and run from the repository root in the same shell. Stop if a check fails.

~~~sh
git clone https://github.com/SWI-MIN/qwen4-expert-scaling.git
cd qwen4-expert-scaling
sha256sum --check --quiet SHA256SUMS
umask 077
export Q4_WORK="$HOME/q4-private-replay"
mkdir -m 700 "$Q4_WORK"
uv sync --frozen --project replay --python 3.12
PY="$PWD/replay/.venv/bin/python"
"$PY" -B replay/harness/prepare.py --fetch
"$PY" -B replay/harness/replay.py
~~~

[prepare.py](harness/prepare.py) checks 29 pinned files against [sources.json](../results/sources.json). Omit `--fetch` to use only the cache. [pilot.py](harness/pilot.py), [pool.py](harness/pool.py) and [bank.py](harness/bank.py) rebuild the exclusions, transformations, difficulty strata, reference answers and checks. [recipe.json](recipe.json) pins the corrected code mutation, historical positions, repeat order and canonical split digests. No generated answer is executed here.

| Private reconstruction | Entries |
|---|---:|
| Main / confirmation pool | 1,000 / 1,100 |
| Validation / reasoning / calibration | 200 / 180 / 100 |
| Historical reuse / pressure conditions | 6 / 18 |

The 2,680 pool entries include unused confirmations. [loads.csv](loads.csv) uses zero-based positions across splits in recipe order. The dry run checks all 30,444 scheduled responses in 1,406 loads against [trial metrics](../results/trials.csv), including item, family and seed mappings. A repeat adds 100,000 times the repeat index to the base seed. These mappings make published surrogate identifiers linkable to reconstructed tasks and seeds. Keep the work directory private.

## 2. Build the research libraries and judge

Use a dedicated disposable Linux host with local Docker, CMake, C++17, Python 3, NVIDIA drivers, nvidia-smi, GPU 0 and a free loopback port 8185. Reference settings are [here](../results/config.json). The original used a 16 GiB RTX 5080, a single 262,144-token slot, Q8_0 KV and 5,632 MiB of GPU expert cache. The load check requires 12,321 MiB of free VRAM. Provide space for weights, downloads, compilation and run artifacts. The runner stops below 2 GiB free or above 4,900 MiB in run/.

1. Put the two [UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) directly in `$Q4_WORK/model/` with [these names and hashes](../results/weights.json).
2. Download both archives from [llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683). Verify with sha256sum, then extract under `$Q4_WORK/b13683/`, keeping the top directories `llama-b13683/` and `cudart-llama-b13683-bin-ubuntu-cuda-12.8-x64/`. The first contains llama-server and libggml-cuda.so.

~~~text
433ecf5a3739a999b839bcaac7cc12618254d7c436313d3fa7afe3645cfac84d  llama-b13683-bin-ubuntu-cuda-12.8-x64.tar.gz
4263b9acd889cbb0adb9a2702fd9ae62f8a88d7cf83ff03d422794cf04d8f35d  cudart-llama-b13683-bin-ubuntu-cuda-12.8-x64.tar.gz
~~~

~~~sh
bash replay/engine/build.sh
Q4_JUDGE_ID=$("$PY" -B replay/engine/build_judge.py)
export Q4_JUDGE_ID
"$PY" -B replay/harness/replay.py --check-runtime
~~~

[build.sh](engine/build.sh) verifies the b13683 commit. To use a trusted local Git mirror, set LLAMA_REPO to its file URL. The build applies [fixed Alpha](engine/alpha.patch) and [routing](engine/routing.patch) separately to clean graph code. The latter includes the Alpha hook. [router.hpp](engine/router.hpp) implements D1–D5, [gaps.hpp](engine/gaps.hpp) adds D6–D8. The [sampler patch](engine/budget.patch) is loaded only for the 8,192-token intervention. The build compiles the graph and sampler with GGML_CUDA disabled and uses the separately supplied CUDA backend at runtime. Do not replace system libraries.

The [judge](harness/judge5.py) runs generated code and tests as an unprivileged user in network-disabled, read-only containers without host mounts. The image build uses only a pinned Python base, the Dockerfile and locked NumPy installation. Containers have limits and leave residual risk. Use a disposable host without secrets, never a production Docker daemon. Runtime checks hash the supplied shards, server, CUDA backend and locally built libraries, check linkage, then run positive and negative synthetic judge tests.

## 3. Run inference deliberately

~~~sh
"$PY" -B replay/harness/replay.py --run --max-loads 1
"$PY" -B replay/harness/replay.py --run
~~~

The first command performs **one real load**. The second resumes through completion. Reuse the same directory, code, image ID and options. To refit D1–D5 on 100 calibration items, add `--calibration refit` from the first invocation onward in a fresh setup. The default uses [published parameters](../results/calibration.json). D6–D8 use gap rules. All dynamic runs use K=8–16 without Alpha. Each turn resets counters and the D5 seed to task seed plus the one-based turn number.

To request a stop, create `$Q4_WORK/run/STOP`. Wait for exit and inspect checkpoint.json and events.jsonl. Remove only that marker before resuming. Committed answers are verified and skipped. Interrupted loads can change timing. No external watchdog is installed. The controller refuses identity drift.

[run.py](harness/run.py) keeps private requests, responses, grades and timings. [report.py](harness/report.py) writes trials.csv, validation.json and six sets of 5.1–5.3 tables under run/. [dynamic.py](harness/dynamic.py) writes routing-costs.json. Inspect complete.json before interpreting results. Never commit the private workspace. The [offline scripts](../reproduction/README.md) analyze the archived release separately.

## What was checked for this release

The maintainers rebuilt seven sets from the pinned sources, matched all job keys and seeds locally, compiled the four libraries from the pinned checkout, ran 825 selector-bound cases and 6,024 gap comparisons, checked linkage and tested the existing judge image. With archived private records, the harness reproduced the 18 matrix CSVs and trials.csv byte for byte, plus validation values, calibration tables and eight route summaries. Dispatch was also simulated.

No new full GPU run was performed for this release. A fresh machine, a rebuilt judge, upstream availability, numerical kernels, sampling and timing can affect results. Private outputs are unavailable for regrading or recomputing the retrospective text-repetition statistic. The v1.0 paper describes the original release scope.
