# M1-W2-R1 重建与封存验证

## 执行身份与范围

- Run `20261216_01` 在获准的 `porcelain_doll` 与 `sim_card_set` 上完成，状态为 `SEALED_COMPLETE`。
- 四臂为 `B0`、`B1`、`B-count-fixed`、`B-mask-fixed`。共 1,515 个对象组、7,575 个五视角图像、226 次原查询反馈；92 个已查询缺陷事件揭示有效 Mask，另有 134 次正常反馈。
- 冻结原 R1 C64 重校准日历按产品恢复并完整执行：porcelain_doll 113 个触发点，sim_card_set 111 个触发点。
- 全流中每个对象组的五视角预测先在全部四臂封存，再揭示原查询视角反馈；Binary 阳性事件的 Mask 只在该事件预测封存后读取。下一组预测使用更新后的状态。全部产品及分支预测封存后才进入测试标签评价。
- C0 normal memory 是四臂共享的正常参考与动态正常更新轨迹。C1 signed correction bank 是各臂独立的有符号纠正记忆，容量为 1,024；C1 负锚不计入 C0，也不参与 C0 候选状态定义。
- 本轮没有新增产品、查询、反馈或标注；没有读取 Type 或未查询 Mask；没有访问保护集。M1-W1-R1 未重跑。

## 历史一致性和 R2 分类

授权的产品身份、事件 tape、查询顺序和 R1 C64 触发日历均可恢复，且四臂在本次共享流内配对。对旧 R1 关键数值状态与逐视角参考评分的核对未达严格历史重建门，因此本轮按预注册规则分类为 `R2 — NEW_MATCHED_DEVELOPMENT_RUN`。主端点完全由本次四臂同流结果计算；旧 R1 的 B0/B1 分数未并入。

下表为无身份信息的历史核对摘要。`Top-32 顺序相符`是命中计数，特征哈希相符项为 0；它们说明本次重建不是严格历史特征/评分复现。

| 产品 | 初始 C0 normal 摘要 | 固定 Support bank 摘要 | 初始 C64 最大绝对误差 | 历史 C64 特征哈希 | 历史测试特征哈希 | B0/B1 Top-32 顺序相符 | B0 最大分数误差 | B1 最大分数误差 | 历史状态事件摘要不匹配 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| porcelain_doll | 相符 | 不相符 | 0.0001293 | 0/64 | 0/3,790 | 200/3,790 | 0.085786 | 0.063164 | 675 |
| sim_card_set | 相符 | 不相符 | 0.0002799 | 0/64 | 0/3,785 | 1,228/3,785 | 0.022696 | 0.011782 | 675 |

严格历史门失败的充分原因还包括固定 Support bank 摘要不一致，以及两产品初始 C64 最大绝对误差超过原 `1e-4` 容差。该身份判断未用测试标签作出。

## 模型、缓存和封条

- 冻结骨干为 DINOv2 ViT-L/14 Reg4，沿用注册的 448 输入、392 中心裁剪、层 `[5, 11, 17, 23]`、28×28 网格与 4,096 维通道。骨干精度 FP16；实际注册特征图按来源适配器输出 FP32 保存；Support/C0 bank 保持原生 FP16。
- 两产品测试特征分别为 `(3790, 784, 4096)` 和 `(3785, 784, 4096)` FP32；各产品 C64 特征为 `(64, 784, 4096)` FP32。另保存基础分数图、Top-32 patch ID/原顺序/`d_N`/特征、Top-32 外最大基础分数及其位置、C1 增量和索引关系。
- DINO 权重 SHA-256：`36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`。固定原生 vendor 快照 `45f9ba81437003b519d1f217ba3268a5d2f13201` 核验通过。运行环境为 Windows `torch` Conda 环境、PyTorch `2.0.1+cu117`、CUDA 11.7、RTX 3090 Ti。
- 缓存验证脚本重算并通过 20 个特征/派生文件的 SHA-256 与大小，共 **103,151,615,084 bytes**。shape/dtype 检查通过。
- 18 个 C0/C1/writer 快照（每产品 9 个）在 CUDA 上恢复通过：共享 C0 digest、四臂 C1 numeric digest、Support bank digest均与封存清单一致；writer 与恢复 bank 的对象身份保持一致。
- 四臂产生 15,160 条 porcelain 和 15,140 条 sim_card_set 逐视角预测，反馈、正常写入、C64 重校准及 group seal 收据数量与冻结规模匹配。所有预测先全局封存再读取评价标签。有效 Mask 92/92，缺失/无效 0，fallback 0；Type 字段读取数为 0。
- `cache_validation.local-only.json` 记录 `PASS`、20/20 文件及 18/18 快照。完整逐行收据、特征、Mask 与快照仅存 local-only 输出目录。

## 资源消耗

- 本轮 GPU 同步计时上界：828.686 秒，即 0.23019 GPU 小时；此前 M1-W1-R1 的已记录上界为 1,253.26 秒，即 0.34813 小时。两者已知实际累计约 0.57832 小时。
- 本轮 4 GPU 小时运行上限与既有 0.3481 小时合计最多 4.3481 小时；低于 30 小时研究族上限。600 小时组合账本余额未记录，也未重置。
- 私有缓存写入前 E: 可用空间约 349.8 GiB，运行后约 251.1 GiB；未删除其他项目文件。最终空间高于 130 GiB 停止保留线。

## 使用过的命令入口

以下为已执行入口的仓库安全形式；本机数据根目录和绝对路径留在 local-only 收据中：

```powershell
& 'D:\anaconda3\envs\torch\python.exe' `
  '<repo>\scripts\research_abmg\m1w2_r1\run_m1w2_r1.py' `
  --r1-run-root '<authorized M1-W1-R1 run root>' `
  --source-json-root '<authorized Real-IAD JSON root>' `
  --image-root '<authorized Real-IAD image root>' `
  --vendor-root '<pinned vendor snapshot>' `
  --output-root '<local-only outputs\research_abmg\m1w2_r1\20261216_01>' `
  --run-id 20261216_01
```

缓存及快照复核使用 `validate_m1w2_r1_cache.py`；封存后机器可读安全聚合使用 `summarize_m1w2_r1_public_aggregates.py`。两者均不运行骨干或实验流。缓存复核只恢复 C0/C1 状态，不访问标签、Mask 或 Type。
