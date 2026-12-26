# NVK compute 測試結果 — P40 (GPU0, nouveau-bound)

**Status: PASS（決定性）** — 2026-12-26

## 結論
Mesa NVK (libvulkan_nouveau.so) 在 Tesla P40 (GP102) 上**成功 dispatch compute shader 並讀回正確結果**。
這證明：nouveau kernel driver + P40 硬體在硬體層級**可以跑 compute**。
先前 m1_compute_probe 的 fifo fault (FECS reads 0x0) 是 **probe 設定 bug**（與刚修的 descriptor-set bug 同類），
**不是**硬體/驅動限制。nouveau 路徑可行。

## 測試
- `nvk_compute.comp` (GLSL 450, local_size 1, storage buffer set0/binding0, main() 寫 0xDEADBEEF)
- `nvk_compute_test.c` (Vulkan 1.0 core; instance→device→storage buffer→descriptor→compute pipeline→cmd buffer→dispatch→wait idle→map+readback)
- 編譯: `glslangValidator nvk_compute.comp -V -o nvk_compute.spv` (536 B)
- 執行: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nouveau_icd.json ./nvk_compute_test nvk_compute.spv`

## 結果
```
[nvk] device[0] = Tesla P40 (NVK GP102) (vendor 0x10de, driverVer 0x006402008)
[nvk] compute queue family = 0
...
[nvk] dispatching...
[nvk] queue idle — dispatch completed
[nvk] readback = 0xdeadbeef (expect 0xdeadbeef)
[nvk] PASS — NVK compute WORKS on this GPU
```
- **3/3 repeat runs PASS** (EXIT=0)，無新 fifo fault。
- dmesg 的 segfault 是修正前的 buggy runs (descriptor set layout 未填 pSetLayouts → null deref)，非成功 runs。

## 除錯軌跡（我的 bug，非 NVK）
1. 初跑 segfault @ 0x50 in libvulkan_nouveau.so（vkUpdateDescriptorSets）。
2. 根因: `VkDescriptorSetAllocateInfo` 未填 `descriptorSetCount=1` + `pSetLayouts=&dsl`（皆留 0）→ ds=null → null deref。
3. 修正後 PASS。

## 策略意涵（待 owner 拍板）
NVK 成功 = nouveau 路徑硬體層可行。下一步兩條：
- **(A) 在 asm 重現 NVK 的 ioctl 序列**（從 /tmp/opencode/mesa 提取 channel/context/dispatch 最小序列）— 零依賴、符合專案 asm 精神，但複雜（≈ gf100_grctx port，現已知可行）。
- **(B) 引擎直接連結 NVK/libvulkan** — 快，但引入 Mesa 依賴（違反零依賴目标）。
