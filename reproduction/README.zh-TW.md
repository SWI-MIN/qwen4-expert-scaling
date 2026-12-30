# 公開資料重算

[English](README.md) · [方法](../methodology/README.zh-TW.md) · [重建題庫與重跑實驗](../replay/README.zh-TW.md)

在 Linux 乾淨副本根目錄使用 Python 3.10 以上。最後一步需 NumPy 2.2.6，若缺少請在獨立環境用 `python3 -m pip install numpy==2.2.6` 安裝。請保持 Python 斷言啟用。

~~~sh
sha256sum -c SHA256SUMS
python3 -B reproduction/analyze.py
python3 -B reproduction/figures.py
python3 -B reproduction/verify.py
~~~

第一行核對完整性。第二、三行會覆寫五份衍生 CSV 與 18 張 SVG。不同 Python 版本的浮點表示可能有差異。最後驗算 validation.json 十二列的分層重抽 2,000 次區間、原始 p、Holm p 與固定 E2 家族，並核對 18 份封存矩陣的計數、配對差與時間總和。數值分析不需 API、GPU、原題庫或模型。程式不重建封存引擎表、PDF、原答評分或文字重複率。

## results/ 資料字典

- **trials.csv** 有 30,444 筆。鍵為 stage、split、config、strategy、item、seed_id。限定比較組後，以 item、seed_id 配對。整數代號是替代索引，搭配重建程式可對回種子。family 標示題族。domain 1–10 對應論文 5.1，level 0–3 為難度，−2 先導題，−3 壓力。六道歷史題請依 split=historical 選取，三題先導、兩題 L0、一題 L3。correct 為 0/1。stop 有 eos、context、no_answer。input、generated、think 跨輪累計，生成量包含思考。seconds 加總回應與工具時間。budget_hit 在自然版留空，限額任一輪達 8,192 記 1，其餘 0。
- 2、3 為固定與動態主測 main 及重測 repeat，動態沿用第二階段原版。重測每道抽中題目另用兩個種子。2x、3x 為追加，**confirm.csv** 關聯 E1/E2 題目。同一原版結果可供多組比較。4 為 think 和 historical，5 為 sealed，4p 是其後的壓力題。策略 8192 為限額。
- **main.csv** 按配置彙整，改對與改錯限相同原版子集。repeat_flips 逐次與原答比較，changed_items 計有任何翻轉的題數。Top-16+A 未測高階欄留空。**arms.csv** 比較兩策略。**pressure.csv** 列均時與答對數。**influence.csv** 依是否有任何一組自然思考超過 16K 拆分 180 題。**routes.csv** 按配置、圖類別加總 **routing.csv**，每筆計數單位為一層的一列決策。
- **matrices/** 六組封存表各含 5.1 成績、5.2 配對、5.3 成本。23 合併 2、3，沒有新增作答。K08 表 Top-8，K16A 表 Top-16+A，底線後為策略。domain 0、difficulty −1 為全部，空白為無資料。5.1 的 flips 計同一 split 內對錯不一的題數。paired macro 取該表全組交集，可能只剩基礎題。5.2 的 delta_tokens 與 delta_seconds 是本組減對照的生成量及秒數配對平均差，family 區間在層內按題族重抽。5.3 的 very_long、severe 分別為超過 16K、32K，wasted 為超過 16K 且答錯，救回率以原版撞窗為分母。
- **sources.csv** 以自然原版在 main、think、sealed 各計一次。he/mb 為 EvalPlus，gs 為 GSM8K，all/pro 為 MMLU 系列，bf/live 為離線 BFCL 衍生題，tw 為 TMMLU+，local 為生成或加工題。**sources.json** 記錄題源，**timing.json** 為背景標記彙總，其餘見[方法](../methodology/README.zh-TW.md)。

[論文](../paper/paper.zh-TW.md)區分驗證與探索。[重現套件](../replay/README.zh-TW.md)可重建題目及重跑推論。原始作答、思考和私人紀錄不公開。
