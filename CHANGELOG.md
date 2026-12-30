# v1.2 · 2026-12-30

The bilingual report adds four pages comparing LUNA, ASTRA, Top-8 and Top-12 and auditing 27 shared misses. The [new grades](results/closed_book.csv) and [audit summary](results/common_misses.csv) are separate from the original 30,444 observations. Original grades remain unchanged. [Offline verification](reproduction/closed_book.py) requires only Python.

中英文報告新增四頁，對照 LUNA、ASTRA、Top-8 與 Top-12，並稽核 27 道八組共同失分題。新增逐題成績與稽核摘要單獨存放，原有 30,444 筆觀察及評分不變。可使用 Python 離線重算。

# v1.1 · 2026-12-30

[Replay kit](replay/README.md) adds D1–D8, the fixed and dynamic graph patches, the intervention sampler patch, task reconstruction and a portable evaluation harness. [MIT-NC](LICENSE-CODE.md) covers original software. The v1.0 papers and data are unchanged. Their descriptions of release contents refer to v1.0. Reconstructed tasks and seeds are now linkable to trial IDs. Original model output remains private.

[重現套件](replay/README.zh-TW.md)新增 D1 至 D8、固定及動態計算圖補丁、限額採樣器補丁、題庫重建與可移植的評測框架。自有程式採 [MIT-NC](LICENSE-CODE.md)。v1.0 論文與成績原封保留，文中公開範圍描述適用於首版。重建後可對回逐題編號及種子，模型原始輸出維持私有。

# v1.0 · 2026-12-30

First public edition. English and Traditional Chinese reports, 18 figures, 30,444 metric records, 18 archived matrices and offline reanalysis scripts. The repetition hypothesis is a retrospective addition. The grades are unchanged.

首版包含英文與繁體中文報告、18 張圖、30,444 筆數值、18 份封存矩陣與離線重算程式。重複續寫假說為事後補充，維持原評分。
