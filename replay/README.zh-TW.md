# 重現 Qwen4 專家擴展實驗

[English](README.md) · [方法](../methodology/README.zh-TW.md) · [離線重算](../reproduction/README.zh-TW.md) · [MIT-NC](../LICENSE-CODE.md) · [第三方條款](THIRD_PARTY.md)

只想核對論文數字，可直接做離線重算。只想知道當時用了哪些題，完成第一步即可。第三步才會發出模型請求。請先核對來源條款。

套件重建 **v0.5 修訂 3 實際完成的組合**。沿用當時的追加、退賽、重測、六組複核和四組長文名單，不隨新成績重新選組。先導資料用於排重及歷史案例。重建後保留集已知，不能再視為新的盲測。

## 1. 重建題庫與核對排程

準備 Linux x86-64、Git、curl、uv 和啟用斷言的 CPython 3.12，原環境為 3.12.3。使用儲存庫外全新、只有本人能讀寫的目錄。以下指令在同一個 shell 內從儲存庫根目錄操作，遇到錯誤先停下排查。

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

[重建入口](harness/prepare.py)按照[來源清單](../results/sources.json)核對 29 份鎖版檔案。拿掉 `--fetch` 只讀快取。[先導抽樣](harness/pilot.py)、[程式題池](harness/pool.py)與[組題程式](harness/bank.py)重建排重、變體、難度、參考答案和測試條件。[重建配方](recipe.json)鎖定修正過的程式變體、歷史題位置、重測次序及各集合雜湊。這一步不執行模型生成的程式。

| 本機重建內容 | 筆數 |
|---|---:|
| 主測／追加確認池 | 1,000／1,100 |
| 保留集／思考題／校準 | 200／180／100 |
| 歷史複用／長文條件 | 6／18 |

2,680 筆題池包含未用到的確認題。[載入表](loads.csv)依配方順序串起各集合，位置從零起算。預演會比對[逐題數值](../results/trials.csv)中的 30,444 次作答、1,406 組載入及題目、題族、種子對應。重測種子為原種子加上重測序號乘 100,000。公開的數值代號因此可對回重建的題目及種子。工作目錄請保持私有。

## 2. 編譯研究函式庫與準備評分器

請用可拋棄的專用 Linux 主機，準備本機 Docker、CMake、C++17、Python 3、NVIDIA 驅動、nvidia-smi、GPU 0 及空閒的本機連接埠 8185。原機為 16 GiB RTX 5080，採[單槽 262,144 token、Q8_0 KV 與 5,632 MiB 專家快取](../results/config.json)。載入檢查要求可用顯存至少 12,321 MiB。磁碟需容納權重、下載、編譯及實驗紀錄。剩餘低於 2 GiB 或 run/ 超過 4,900 MiB 時會停止。

1. 將兩份 [UD-IQ4_XS 分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS)直接放進 `$Q4_WORK/model/`，核對[檔名和雜湊](../results/weights.json)。
2. 從 [llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683)取得下列兩個檔案。先用 sha256sum 核對，再解壓到 `$Q4_WORK/b13683/`，保留 `llama-b13683/` 及 `cudart-llama-b13683-bin-ubuntu-cuda-12.8-x64/` 兩層並列目錄。前者包含 llama-server 和 libggml-cuda.so。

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

[編譯腳本](engine/build.sh)會驗證 b13683 提交。可將 LLAMA_REPO 設為可信任本地 Git 鏡像的 file URL。[固定 Alpha](engine/alpha.patch)與[路由補丁](engine/routing.patch)各自套用於乾淨的計算圖原始碼，後者已包含 Alpha 開關。[router.hpp](engine/router.hpp)實作 D1 至 D5，[gaps.hpp](engine/gaps.hpp)補上 D6 至 D8。[採樣器補丁](engine/budget.patch)只在 8,192 限額組載入。編譯研究函式庫時關閉 GGML_CUDA，執行時另載入上游 CUDA 後端。請勿替換系統函式庫。

[評分程式](harness/judge5.py)在無網路、唯讀、無主機掛載的容器內以低權限執行生成程式及測試。建置只使用鎖定的 Python 基底、Dockerfile 與固定版 NumPy。即使設有資源限制，執行外來程式仍有風險。請使用沒有機密的隔離主機，避免使用正式環境的 Docker。執行前檢查會核對模型分片、伺服器、CUDA 後端與本地研究庫的雜湊，檢查動態連結，再用正反範例驗證評分器。

## 3. 開始真實推論

~~~sh
"$PY" -B replay/harness/replay.py --run --max-loads 1
"$PY" -B replay/harness/replay.py --run
~~~

第一行會**實際跑一組載入**，第二行接續至完成。續跑時維持相同目錄、程式、映像 ID 和選項。預設沿用[公開校準表](../results/calibration.json)。若要以 100 題重新校準 D1 至 D5，請使用全新環境，從第一行起每次都加 `--calibration refit`。D6 至 D8 採落差規則。動態組統一使用 8 至 16 位專家，關閉 Alpha。每輪重設計數器，D5 種子為題目種子加上從 1 起算的輪次。

需暫停時建立 `$Q4_WORK/run/STOP`，等待程序退出，再檢查 checkpoint.json 與 events.jsonl。續跑前只移除該停止標記。程序會核對並略過已提交的答案，部分批次重載可能改變時間。程式會檢查續跑設定，未安裝主機自動喚醒服務。

[執行器](harness/run.py)將請求、作答、評分和時間存於私人目錄。[報表程式](harness/report.py)在 run/ 產生 trials.csv、validation.json 與六組 5.1 至 5.3 矩陣。[動態程式](harness/dynamic.py)產生 routing-costs.json。解讀前先檢查 complete.json。請勿提交私人目錄。[離線重算](../reproduction/README.zh-TW.md)另用原版封存資料。

## 發布前驗證

已從鎖版來源重建七組題集，在本機比對所有任務鍵與種子，以鎖版原始碼編譯四份函式庫，完成 825 個選取範圍檢查與 6,024 次落差演算法比對，並核對函式庫連結及既有評分映像。使用私人封存紀錄重製的 18 份矩陣 CSV 與 trials.csv 逐位元相同，複核數值、校準表和八組路由統計也與原件一致。另以模擬方式驗證完整派題。

這次發布沒有重新跑完整 GPU 實驗。移機、新建評分映像、上游檔案可取得性、數值運算、抽樣與計時都可能造成差異。外部讀者無法重評未公開的原始作答，也無法重算事後文字重複率。v1.0 論文記載的是首版公開範圍。
