# Token-Pruning-Aware Systolic Accelerator for Vision Transformer FC1

> 三人、約四週的 ML–hardware co-design 專案。研究 token pruning 能否對已具備 activation reuse、weight prefetch 與 output overlap 的 FC1 加速器帶來額外收益。

## 1. Problem & Motivation

ViT 的 FC1 對每個 token 執行矩陣乘法，但各 token 對分類的貢獻不同。減少不重要的 tokens 有機會降低後續運算與資料搬移。

**研究問題：在維持可接受分類準確率的前提下，token pruning 能否降低已優化 FC1 硬體的延遲？**

MAC 減少不等於硬體加速：score、top-k、compaction 有成本，尾端不足一個 tile 的資料也會造成利用率下降。本專案將共同評估 accuracy、cycles、buffer 與控制成本。

## 2. Key Prior Work & Baselines

| Prior work | 核心概念 | 本專案承接的方向 |
|---|---|---|
| [EViT, ICLR 2022](https://arxiv.org/abs/2202.07800) — *Not All Patches are What You Need: Expediting Vision Transformers via Token Reorganizations* | Class-token attention 引導 token 選擇，保留重要 tokens、融合其餘 tokens | 減少 token 數，降低後續 attention 與 FFN 工作量 |
| [HeatViT, HPCA 2023](https://arxiv.org/abs/2211.08110) — *Hardware-Efficient Adaptive Token Pruning for Vision Transformers* | Attention-based selection、8-bit 量化、FPGA 設計與 latency-aware training | 同時考慮 pruning 的準確率與實際硬體成本 |

本專案第一版使用較簡單的 magnitude selection，不融合被丟棄的 tokens；聚焦於 FC1 IP 的 compaction、可變 token 排程及資料搬移整合。上述論文是概念與架構參考，並非已重現的性能 baseline。

| 實驗 baseline | 比較目的 |
|---|---|
| 不 pruning + prefetch + output overlap | 衡量 pruning 對已優化架構的額外收益 |
| Random pruning，相同保留比例 | 衡量 token selection 的價值 |
| Serialized / prefetch only / output overlap only | 區分各資料搬移優化的貢獻 |

## 3. Proposed Approach

### 3.1 Algorithm

- 使用 timm 預訓練 `deit_tiny_patch16_224.fb_in1k`，不重新訓練。
- 在第 5 個 Transformer block 前（Python `blocks[4]`），由原始 block input 計算 patch-token score：`score_i = mean_j(x_ij²)`。
- 主要設定保留 75% patch tokens：196 個 patch tokens 選出 147 個，加上 CLS 共 **148 tokens**；原序列為 197 tokens。
- 保留 CLS 與原 token 順序，後續八個完整 blocks 使用縮短序列；不是只刪除 FC1 的 rows，避免 residual 維度不一致。
- 50% 作為 accuracy–performance 取捨對照組；目前結果不支持將它作主要設定。

### 3.2 Accelerator

FC1 GEMM：`Y = X × W1`，其中 `X: [T,192]`、`W1: [192,768]`。

| 模組 | 目的 |
|---|---|
| Token compaction engine / buffer | 依選擇 indices，按原順序 gather tokens，產生連續資料 |
| Variable-token controller | 根據有效 T 排程 tiles，處理尾端有效 rows |
| Activation panel SRAM | 載入一組 activation panel 後，跨 output-channel tiles 重用 |
| Weight ping-pong buffers | 計算與下一組 weight 預取重疊 |
| Output ping-pong buffers | 計算與 output transfer 重疊 |
| 16×16 systolic array | W8A8 乘法，INT32 accumulation |

### 3.3 Baseline / Proposed 架構比較

下面比較的是 FC1 IP 輸入路徑。演算法中的 pruning 發生在完整 block 邊界；同一組 token indices 也必須用於後續 attention、residual 與 FFN 的軟體執行。

![Baseline 與 Proposed 架構比較](figure/fig_3_3_baseline_proposed.svg)

兩者共用相同 array、FC1 buffer 配置與外部頻寬，均支援 weight prefetch 與 output overlap。Proposed 的額外 compaction／indices 儲存與控制成本必須另列，尚不能宣稱整體資源完全相同。

### 3.4 Shared Memory 與控制路徑

![Shared Memory 與控制路徑](figure/fig_3_4_memory_control.svg)

Memory load 與 output store 共用外部 port。SRAM banking／讀取頻寬須足以供應 array，並由 RTL 驗證 buffer 在覆寫前已完成使用。

## 4. Preliminary Results

### 4.1 Accuracy：完整 Python ViT 推論

使用 Imagenette validation split 的分離子集：300 張 calibration、500 張早期測試、1,000 張另一批測試；pruning 獨立測試另外排除上述所有已用 indices，每類選取相同數量。實際張數以 Cell 12 輸出與 `pruning_test_ids.csv` 為準。

FC1 使用 W8A8 fake quantization，其餘 operations 維持浮點。

| 方法 | 保留 patch tokens | 獨立測試 accuracy | 全部 12 個 FC1 的理論 MAC 減少 |
|---|---:|---:|---:|
| 不 pruning | 100% | 74.859% | 0% |
| Random，三個 seeds 平均 | 75% | 72.618% | 16.582% |
| **Magnitude** | **75%** | **74.689%** | **16.582%** |
| Magnitude | 50% | 71.299% | 33.164% |

75% magnitude 比 random 平均高約 2.07 個百分點；相對不 pruning，觀測 accuracy 下降約 0.17 個百分點。其差異的 paired-bootstrap 95% CI 為 **[−1.073, +0.791] 個百分點**，尚不能宣稱無損或保證下降小於 1 個百分點。

### 4.2 Hardware：Python 排程模型

設定：16×16 array、32-token panel、16 B/cycle 外部頻寬、weight loader 64 elements/cycle。每 tile 使用 `K + 2P − 2` compute cycles，並計入尾端 tile 與資料搬移。模型使用固定 weight-prefetch 優先策略及 panel 邊界排空。

| 設計 | 12 個 FC1 + 一次 selector 的估計 cycles | 加速比與比較對象 |
|---|---:|---|
| Serialized，不 pruning | 2,934,864 | 起始 baseline |
| Prefetch + output overlap，不 pruning | 1,712,016 | 相對 serialized：1.714× |
| **Combined + 75% token 保留** | **1,501,580** | 相對 combined 不 pruning：**1.140×** |
| Combined + 50% token 保留 | 1,224,124 | 相對 combined 不 pruning：1.399× |

75% selector overhead 假設：score 9,408、top-k 28,812、compaction 14,208、quantization 1,776，合計 **54,204 cycles**。這些是吞吐量與演算法預算，未經 RTL 測量。

**預計 total speedup（目前模型）：** `2,934,864 / 1,501,580 ≈ 1.95×`，相對 serialized baseline 約減少 **48.84% cycles**。相對已優化 combined baseline，pruning 額外減少 **12.29% cycles**。

此結果只涵蓋 FC1 與 selector，**不是整個 ViT 端到端加速，也不是 GPU 實測時間或已完成的 ASIC 效能**。

## 5. 已完成的 Custom Python 模擬

| 實作 | 放置位置 | 用途 |
|---|---|---|
| `QuantFC1(nn.Module)` | 取代每個 `block.mlp.fc1` | W4/W8 weights、A8 activations fake quantization，再使用浮點 `F.linear` |
| Token-pruning forward pre-hook | `model.blocks[4]` | Magnitude／random selection，保留 CLS 與 token 順序，用 `gather` 縮短序列 |
| 獨立 Python cycle model | 不在 model forward 中 | 模擬 FC1 tiling、buffer readiness、prefetch、output overlap 與 selector overhead |

主要 pruning 數據固定全 FC1 W8A8，不混入先前 W4/W8 mixed-precision 實驗。Mixed precision 可作延伸，未列為四週必要交付。

## 6. 實作範圍與待辦

### 必要交付

- [ ] 凍結 tensor／indices／有效 T／ready-valid 介面與 quantization 規則。
- [ ] 建立 INT8 inputs、INT8 weights、INT32 accumulators 的 Python golden model。
- [ ] 完成參數化 systolic array、activation SRAM、weight/output ping-pong buffers。
- [ ] 完成 token compaction 與可變 token controller，測試 T = 197／148／99 及其他尾端案例。
- [ ] 實作 baseline 與 proposed，並可分別開關 prefetch、output overlap、compaction。
- [ ] 以 cocotb scoreboard 比較 outputs，檢查 token 順序、資料遺失／重複、buffer lifetime。
- [ ] 測試隨機 backpressure、reset、尾端 tiles，以及有限工作負載排空。
- [ ] 比較 RTL cycles 與分析模型，記錄差異來源。
- [ ] 列出新增 buffer 容量與控制資源；取得可用的 synthesis 面積／時序結果。

### Selector 邊界

第一版由 Python 產生 selected indices，RTL 負責 compaction 與 FC1；效能報告須另外納入軟體 selector 與資料交接成本。現有 54,204-cycle selector 模型不等同 Colab 或 host CPU 的實測。

若時間允許，再實作硬體 selector。現有 accuracy 使用 FP32 magnitude score；改為 INT8／fixed-point score 前須另行驗證 selection 與 accuracy，不能直接沿用目前數字。

Attention、LayerNorm、GELU、FC2、residual、classifier 在 Python 執行。FC1 RTL IP 输出為 integer accumulations；bias、dequantization 等邊界處理須在介面文件中明確定義。

## 7. 工具、資料與環境

| 工作 | 工具／語言 | 環境 | 資料來源 |
|---|---|---|---|
| Accuracy evaluation | Python、PyTorch、timm、torchvision | Colab GPU；可移植至本地 GPU | timm pretrained DeiT-Tiny、torchvision Imagenette |
| Cycle analysis／圖表 | Python、NumPy、pandas、Matplotlib | Colab 或 local PC，CPU 即可 | 模型維度、固定 hardware assumptions、accuracy CSV |
| RTL implementation | SystemVerilog | Linux local PC／校內 server | Python 匯出的 quantized tensors、indices、golden outputs |
| Verification | Verilator、cocotb、波形工具 | Linux | Golden vectors、random backpressure／reset cases |
| Synthesis（工具可用時） | Yosys 或校內 EDA flow | Linux／EDA server | 完成的 RTL 與指定 clock／library constraints |

四週必要成果以 RTL simulation 為主，不依賴 FPGA board 或完成整顆 ASIC。未安裝 Verilator／cocotb 的環境需另外建置，現有 Colab inference 不代表 RTL 環境已完成。

## 8. 三人分工與時程

| 成員 | 主要責任 | 交付物 |
|---|---|---|
| A：Algorithm & Modeling | 維護 pretrained model、pruning、split manifest；輸出 vectors；校準成本模型 | Accuracy／CI、golden tensors、cycle model、prior work |
| B：RTL Architecture | Array、buffers、loader、compaction、variable-token controller | Baseline／proposed RTL、架構圖、介面規格 |
| C：Verification & Evaluation | Cocotb scoreboard、backpressure／reset tests、效能與資源比較 | Regression、RTL cycle CSV、ablation 與資源圖 |

| 週次 | 共同里程碑 |
|---|---|
| Week 1 | 凍結接口與範圍；基本 FC1 array 與 golden model 一致 |
| Week 2 | 完成 buffers／compaction／variable T；baseline 與 proposed 可執行 |
| Week 3 | 完成壓力驗證、頻寬掃描、ablation、模型對照；有條件時 synthesis |
| Week 4 | 凍結程式與設定；整理結果、限制與 10 分鐘簡報 |

## 9. 預期圖表與完成標準

| 圖表 | Proposal 可展示 | 後續 RTL 驗證 |
|---|---|---|
| Baseline／proposed 架構比較 | 本 README 架構圖 | 補上實際 buffer 容量、ports 與資料格式 |
| Accuracy–cycle trade-off | 不 pruning／75%／50%，cycles 標示 estimated | 換成 RTL cycles，納入量測的 selector 成本 |
| Token selection 比較 | Magnitude vs random；accuracy CI 與 seed variation 分開標示 | 若改 selector precision，新增對應 accuracy |
| Hardware ablation | Serialized／prefetch／store overlap／combined × pruning | 相同配置下的 RTL 測量 |
| Bandwidth sensitivity | Python 掃描 4／8／16／32／64 B/cycle | RTL memory backpressure 對應測量 |
| Hardware cost | 說明將量測的項目 | 額外 SRAM、logic area、timing；沒有工具時只報可驗證資源 |

成功標準：在可重現 accuracy 評估與相同 FC1 運算配置下，量化 token pruning 的額外 cycle 收益及其資源代價；若 RTL 未達到模型預期，分析 selector、memory arbitration、buffer 與尾端 tiles 的影響。

10 分鐘簡報：Problem & motivation 1.5 分、prior work 1.5 分、架構與方法 3 分、初步結果 2 分、驗證計畫與限制 1 分，預留 1 分轉場。
