# M0 離線研究 — BAR0 MMIO context 與 RM GPFIFO channel 共享性

> 狀態：M0（離線研究）。本文件只做靜態證據盤點，不跑硬體、不碰 GPU0/GPU1、不跑 `make test-hello`。
> 來源：設計文件 `docs/superpowers/specs/2026-12-26-nouveau-gf100-grctx-design.md`、
> 計畫文件 `docs/superpowers/plans/2026-12-26-nouveau-gf100-grctx.md`（Task 1）、
> `00-engine/kernels/sm61/dense/nvrm.asm`（`gpu_init` / `gpu_submit_compute`）、
> `00-engine/kernels/sm61/dense/nvrm_consts.inc`、
> `00-engine/kernels/sm61/dense/README.md`、
> `00-engine/kernels/sm86/dense/nvrm.asm`（已驗證參考）。

## 1. 設計文件中的 BAR0 暫存器表

以下偏移與用途轉錄自設計文件（`gf100_grctx` 架構表與檔案佈局），
**未經本專案硬體驗證**；driver 580.196.07（Pascal 最後分支）上的實際行為需硬體實測。

| 偏移 | 用途（設計文件） | 來源 |
|---|---|---|
| `0x404170` | `FE_PWR_MODE_FORCE_ON`（電源/重置，強制開啟，等 PENDING 清除） | 設計文件架構表 ① |
| `0x408004` / `0x408008` | bundle lo / hi（context buffer 參數） | 計畫 Task 2 `CTX_BUNDLE_LO/HI` |
| `0x40800c` / `0x408010` | pagepool lo / hi | 計畫 Task 2 `CTX_PAGEPOOL_LO/HI` |
| `0x40802c` | SCC RAM init（寫 `1`） | 設計文件架構表 ② |
| `0x408060` | 設計文件未明示用途（僅列於計畫 Task 1 暫存器清單） | 計畫 Task 1 Step 1；**用途待確認** |
| `0x408700` ~ `0x40870c` | 設計文件未明示用途（僅列於計畫 Task 1 暫存器清單，範圍） | 計畫 Task 1 Step 1；**用途/範圍待確認** |
| `0x409500` | channel addr（讓 channel current，FECS/FUC） | 設計文件架構表 ⑤ |
| `0x409504` | start bit（讓 channel current） | 設計文件架構表 ⑤ |
| `0x409800` | channel status（poll） | 設計文件架構表 ⑤ |
| `0x409840` | FECS bind（讓 channel current） | 設計文件架構表 ⑤ |
| `0x409b00` | unload status（poll） | 設計文件架構表 ⑦ |
| `0x409b04` | unload ctrl（清 bit31 觸發 unload） | 設計文件架構表 ⑦ |

設計文件另列但不在上述清單的相關值：context buffer `CB_RESERVED 0x80000`、
instance block `inst+0x0210/0x0214`（context addr）、fake context-switch
interrupt `0x409000 = 0x100`。這些同樣未經硬體驗證。

## 2. `ctxgf100.c` 函數表

以下函數名轉錄自計畫 Task 1 Step 1（源自設計文件對 nouveau `ctxgf100.c` 的盤點）。
**本 repo 內沒有 `ctxgf100.c` 原始碼**，本研究未對函數簽名、參數或實作逐一核對；
下表僅為名稱清單，簽名/行為待 Task 2 以實際上游來源確認。

| 函數 | 備註 |
|---|---|
| `main` | context 產生主入口（`grctx->main(chan)`） |
| `unkn` | 未命名/未分類子函數 |
| `hub` | hub 相關暫存器 |
| `gpc` | per-GPC 暫存器 |
| `tpc` | per-TPC 暫存器 |
| `ppc` | PPC 相關暫存器 |
| `icmd` | icmd 相關 |
| `mthd` | method 相關 |
| `bundle` | bundle 相關 |
| `pagepool` | pagepool 相關 |
| `attrib` | attrib 相關 |
| `sm_id` | SM id 相關 |
| `tpc_nr` | TPC 數量相關 |
| `r4060a8` | 暫存器 `0x4060a8` 相關（名稱即暫存器偏移） |
| `rop_mapping` | ROP mapping |
| `alpha_beta_tables` | alpha/beta tables |
| `max_ways_evict` | max ways evict 相關 |
| `r419cb8` | 暫存器 `0x419cb8` 相關（名稱即暫存器偏移） |

## 3. 離線 gate 驗證

執行（2026-12-26，離線）：

```sh
cd 00-engine/kernels/sm61/dense && make audit
```

結果：**通過**（exit 0）。

- `audit_sass_sm61.py`：52 real kernels（44736 slots）、13 EXIT-only stubs、
  2 symbol aliases（67 exported `k_*` symbols，45152 total SM61 slots，361216 bytes），
  0 illegal opcodes。
- `provenance_sm61.py`：**51/51** ptx streams byte-exact（`-O0`=44，default=7），
  輸出 `PROVENANCE OK`。

此結果與計畫預期（PROVENANCE OK 51/51）一致，未修改任何既有檔案。

## 4. Sharing verdict：RM GPFIFO channel（0xC06F）與 BAR0「channel current」是否共享同一個硬體通道？

### Verdict：**unknown**

### 證據鏈（僅靜態證據）

支持「無法從現有證據定案」的證據：

1. **現有 `gpu_init` 完全走 RM ioctl，不碰 BAR0。**
   `nvrm.asm:1329-1356` 以 `rm_alloc` 建立 `PASCAL_CHANNEL_GPFIFO_A (0xC06F)`
   channel（`NVCHAN_*` 參數，`NVCHAN_ENGINETYPE` 刻意留 0，見 `nvrm.asm:1345-1347`），
   取得不透明 handle `GPU_HCH_COMP`，再以 `rm_alloc` 附加 `0xC1C0` 物件。
   `gpu_submit_compute`（`nvrm.asm:611-650`）只寫 GPFIFO ring 並更新
   `USERD.GPPut`（`nvrm.asm:638-644`），註解明言 Pascal 無 doorbell、
   PBDMA 輪詢 `USERD.GPPut`（`nvrm.asm:637`）。
   `nvrm.asm:1181-1182` 明言「NO USERMODE alloc on Pascal — no BAR0 doorbell
   object exists」。全檔無 BAR0 映射、無 FECS bind、無 `0x409500/0x409840` 寫入。

2. **RM channel handle 是 RM 內部不透明物件，BAR0 寫入要綁定它需要額外橋接證據。**
   設計文件的 BAR0 步驟 ⑤（`0x409840` FECS bind + `0x409500` channel addr +
   `0x409504` start）假設存在一個可被 FECS 定位的 channel，但現有程式碼從未
   產生/保存任何 FECS 可定位的識別資訊；`gpu_init` 拿到的 `GPU_HCH_COMP`
   是 RM ioctl 回傳的 handle，靜態證據無法證明它與 BAR0 暫存器所指的
   channel 是同一個硬體通道。

3. **既有 Xid 13 證據顯示 RM ctxgen 是內部建構、client 無注入路徑。**
   `README.md`（Hardware status）記載：channel 的 GR context 為 `0xC197`
   （PASCAL_B 3D），compute 以 `0xC1C0`/`0x8060` dispatch，導致
   `Xid 13 Graphics Exception: Class 0xc1c0 Subchannel 0x1 Mismatch`；
   `SET_OBJECT` subchannel rebind 無法改變 channel context class，
   RM `flags=0` 時 ctx buffer 由 RM 在 channel 建立時內部分配
   （`kernel_channel.c:224-225`），client 無法傳入 ctx buffer。
   這證明 **RM 路徑的 context class 由 RM 內部決定**，但並不證明
   BAR0 MMIO 寫入會（或不會）作用在同一個 channel 上——兩者從未同時嘗試過。

4. **sm86 已驗證參考同樣是 RM 路徑，不是 BAR0 證據。**
   `00-engine/kernels/sm86/dense/nvrm.asm` 以 `alloc_gpfifo_channel`
   （`AMPERE_CHANNEL_GPFIFO_A = 0xC56F`）經 RM ioctl 建 channel，
   `gpu_submit_compute` 亦只寫 ring + `USERD.GPPut`，無 BAR0 MMIO context
   build。它證明 RM ioctl 路徑在 Ampere/Ada 上可運作，但對
   「BAR0 寫入與 RM channel 是否共享」沒有任何直接證據。

5. **設計文件本身將此列為最高風險硬閘。**
   設計文件「風險」段明言：BAR0 MMIO context 與 RM channel 是否共享同一個
   硬體通道未確認；若不相通，混用會產生「RM 以為 0xC197、BAR0 以為自己建的」
   分裂，dispatch 仍 fault。計畫 Task 1 Step 3 亦要求：verdict 為 `unshared`
   時停止並升級，不要開始 Task 2。

### 為何不是 `shared` 或 `unshared`

- 不是 `shared`：沒有任何靜態證據（程式碼、文件、既有實驗）顯示
  BAR0 寫入會作用在 RM `0xC06F` channel 上；現有程式碼從未嘗試。
- 不是 `unshared`：同樣沒有證據證明 BAR0 寫入必然作用在別的通道上；
  「從未嘗試」不等於「必然不通」。要下 `unshared` 需硬體實驗反證
  （例如 BAR0 bind 後 `0xC1C0` mismatch 仍現），本研究未跑硬體。

### 缺什麼證據（需硬體實測才能定案）

1. 在 GPU0（04:00.0）上以 BAR0 MMIO 執行設計文件步驟 ①~⑦
   （`0x404170` 強制開啟 → `0x40802c` → `0x409840`/`0x409500`/`0x409504`
   bind → `0x409800` poll → `0x409b04`/`0x409b00` unload），
   並觀察 `journalctl -k` 是否出現 Xid 13（`Class 0xc1c0` mismatch）
   是否消失。
2. 驗證 BAR0 bind 後 `gpu_submit_compute` 的 GPFIFO ring 是否被同一
   硬體通道取走（例如 `USERD.GPGet` 前進 / `k_smoke` `out[0..255]`
   數值正確，而非僅 sem 到達）。
3. 若 BAR0 bind 需 FECS handle，需確認該 handle 如何從 RM channel
   建立流程取得（現有 `GPU_HCH_COMP` 是否可用，還是需額外 RM ctrl）。

在上述硬體實測完成前，**不得將 verdict 升級為 `shared` 或 `unshared`**，
Task 2（`ctx_consts.inc`）與 Task 3（`ctx_init` 插入 `gpu_init`）不應以
「已確認共享」為前提推進。
