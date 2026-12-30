# 增加專家能讓 Qwen4 更聰明、更快嗎？

[English](README.md) · [完整論文](paper/paper.zh-TW.md) · [PDF](paper/paper.zh-TW.pdf) · [研究方法](methodology/README.zh-TW.md) · [重算步驟](reproduction/README.zh-TW.md) · [限制](limitations.zh-TW.md) · [重建題庫與重跑實驗](replay/README.zh-TW.md)

**同樣 1,000 道題，Top-12 比 Top-8 多答對 23 題，多花約 8 分鐘。** 在單張 RTX 5080 上運行 Qwen4-35B-A3B UD-IQ4_XS，思考變短不保證等待變短。D2 的平均思考量減少約 23%，每正解卻從 6.23 增至 8.06 秒。

固定單槽 256K，測試 11 種固定配置與 8 種逐 token 動態路由。30,444 筆作答包含配對、追加確認、失敗及重測。下列六組以 high 自然思考進行保留集複核。

| 配置 | 主測 / 1,000 | 保留 / 200 | 主測秒／正解 | 主測思考超過 16K |
|---|---:|---:|---:|---:|
| Top-8 | 864 | 176 | 6.23 | 2 |
| Top-12 | 887 | 181 | 6.63 | 5 |
| Top-16 | 880 | 180 | 6.96 | 3 |
| D2 | 879 | 168 | 8.06 | 1 |
| D3 | 884 | 176 | 9.47 | 3 |
| D7 | 889 | 183 | 8.77 | 2 |

**本機試用建議**　一般工作先試 Top-12、不開 Alpha。若在意延遲，保留 Top-8。D7 在兩批題目都領先，但含重測的生成路由事件有 98.70% 選了 16 位。保留集比 Top-8 高 3.5 個百分點，配對 95% 區間 −0.0125 至 +7.5，單側 p = 0.0946。尚無法確認優於原版。

![各能力相對原版的變化](figures/10.svg)

灰列為原版答對率（%），其他格以顏色及正負號呈現百分點差。八組依使用情境比較，欄序為程式理解、邏輯、指令、工具，接著程式生成、數學、繁中、文件，最後為科學及知識。[完整 19 組](figures/09.svg) · [同題得失](results/matrices/tables-23/5.2.csv)

## 三項值得注意的觀察

- 同 K 的五組 Alpha 配對皆下降。Top-16+A 在基礎檢查後退賽，這一對只比較 400 題。
- 8,192 思考預算在六組共用的 180 道題省時 40.9%，淨節省的 95.2% 來自四題。刻意挑出的六道歷史難例則從 24/36 降至 16/36。
- 128K 與 252K 的 48 次作答皆通過，但只涵蓋六個共用題族。論文最後提出高 K 撞窗與重複續寫的待驗證假說。

**繁體中文關鍵字**　本地大語言模型 · 混合專家模型 · 啟用專家數量 · 固定與動態專家路由 · 思考預算 · 過度思考（雷霆大思考） · 長上下文推論

**Keywords**　Qwen4-35B-A3B · Mixture of Experts (MoE) · inference-time expert scaling · fixed and dynamic Top-K routing · Token Alpha · reasoning budget · overthinking · long-context inference

[18 張圖](figures/) · [逐次數值](results/trials.csv) · [完整矩陣](results/matrices/) · [文獻](paper/references.bib) · [引用](CITATION.cff) · [權利說明](RIGHTS.md) · [版本紀錄](CHANGELOG.md)

單機技術研究報告，由 AI 協助統計與審閱，未經外部同儕審查。公開套件支援離線重算與重建實驗。重建後可將逐題編號對回題目和種子。原始作答、思考、權重及推論執行檔未公開。自有程式採用 [MIT-NC 非商用授權](LICENSE-CODE.md)。
