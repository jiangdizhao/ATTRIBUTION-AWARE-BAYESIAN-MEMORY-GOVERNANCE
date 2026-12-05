# LP-P1-A — Contextual Evidence Preparation

**日期：** 2026-12-01\
**仓库分支 / HEAD：** `stage3-eg-famar-execution` / `bce756d1f04e37b9b269cde3e3715a6152fab68a`\
**状态：** `CONTRACT_PREPARED / FEATURE_DERIVATION_HOLD`\
**决定：** `HOLD`（仅指尚未获准的特征池化和 A-I 运行；不是 Direction A 的科学 `NO_GO`）

> 本文的 LP-P1-A 是 2026-12-01 的上下文证据准备任务，不等同于历史 D6-P1-A 全图 CLS 特征提取。本文只核对元数据、既有报告和代码接口；未读取特征张量、图像、mask 或新标签，没有训练、推理、GPU 操作或实验运行。

## 1. 当前就绪度与结论

| 项目 | 状态 | 结论 |
|---|---|---|
| 102 个 D-fit / D-dev 身份及角色 | VERIFIED | 由既有注册输入清单定义；54 个 D-fit、48 个 D-dev，后者属 24 个登记组。 |
| DINOv2 空间缓存身份与几何 | VERIFIED | 102/102 项的源 SHA、规范化数组 SHA、缓存行均可对应；可用同一份缓存做全局和 patch 池化。 |
| DINOv2 102 项的人工点坐标 | UNKNOWN | P3-G1B 点坐标 schema 已核实，但 P3 与 E2-A1 的 102 项没有精确源 SHA 重叠；不把 P3 点转用到这 102 项。 |
| W / X 开发划分 | VERIFIED（开发可定义） | 现有 tape 保持固定；X 为主要跨产品开发诊断，W 为次要同产品诊断。两者均非独立确认集。 |
| D-conf | BLOCKED / 未授权 | 当前没有可用 D-conf；sealed/HOLD 的历史文件级交集仍 UNKNOWN。 |
| 特征池化、A-I 学习比较 | BLOCKED pending authorization | 本任务没有授权打开张量；也没有现成的上下文特征构造器或 A-I runner。 |

执行计划 v1.2 将 A2 与 A3/ECKC 置于优先位置、A1 保留为候选表征/机制支撑，并把 ABMG 保留为实质独立并行备选。本文只准备 A1 的上下文证据屏查合同，不改变该排序，不声称 A1 是新算法，也不自动推进实验。

## 2. 最小资产与身份审计

### 2.1 主 A-I 候选：E2-A1 共享 DINOv2 缓存

本轮允许的精确身份集合是现有 102 行注册清单中的 opaque `image_id`，不另行扩展：

| 角色 | 数量 | 来源与现有状态 | 用途边界 |
|---|---:|---|---|
| D-fit | 54 图像 | `aristrops/mvtec-concepts` 固定 revision；capsule、metal_nut、wood；PILOT_EXPOSED。既有审计首标为 27 Present、25 Absent assessable、2 Uncertain；D4B 已知 4 对 dHash ≤4。 | 同一批 52 个二元首标作为每种表示的初始监督；两条 Uncertain 不作负例。物理对象 ID UNKNOWN。 |
| D-dev | 48 视角 | Real-IAD，24 个 `(product, sample_key)` 登记组、6 产品；NEW_STUDY_PILOT_EXPOSED。全组另外 72 个视角也已曝光但未标注，不可视作 Absent。 | 只按已登记 W/X tape 做开发期预测、反馈和未来评价；同组其他视角不成为独立未来样本。物理工件独立性仍是 INFERRED。 |
| D-conf | 0 | 未识别、未打开、未授权。 | 不得用当前任一曝光组或可识别近重复构造确认集。历史 sealed/HOLD 文件级重叠 UNKNOWN。 |

注册清单及已核对的缓存身份：

| 工件 | 路径 / 身份 | 当前复核 |
|---|---|---|
| 输入 allowlist | `outputs/research_d6/p2/e2a1/registered_input_manifest.csv`，SHA-256 `820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63` | 102 行、102 个唯一 ID；54 D-fit / 48 D-dev。 |
| 规范化 manifest | `outputs/research_d6/p2/e2a1/canonical_manifest.csv`，SHA-256 `0fca669b4f69ed2071b4f4c0ce8f60728c6bd0e6efe126be580f23037b748133` | 102 行；与输入清单逐项 source SHA 对应；content rectangle 均为 `[0,0,448,448]`。 |
| DINOv2 feature manifest | `outputs/research_d6/p2/e2a1/dinov2/feature_manifest.csv`，SHA-256 `3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf` | 102 行；输入 ID、source SHA、canonical array/file SHA 均 0 缺失、0 多余、0 不匹配。 |
| DINOv3 feature manifest | `outputs/research_d6/p2/e2a1/dinov3/feature_manifest.csv`，SHA-256 `20e100671344422779d848f7664cdb6290d7fe4cd0e1ed1ea09f108fe0a01887` | 同样与 102 项身份对应；本次不选用。 |

推荐当前单一 backbone 为 DINOv2 ViT-L/14 Register：checkpoint SHA-256 `36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`，本地源树 SHA-256 `7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`。E2-A1 使用 RGB、EXIF transpose、448×448 letterbox、ImageNet normalization；共享接口为 `d6.e2.shared_spatial_tokens.v1`。CLS 为 `(1024,)`，patch 为 `(1024,1024)`、按 row-major 对应 32×32 网格、patch 边长 14，valid mask 为 `(1024,)`；各 token 已分别 L2 normalize、FP32。此 mask 只表示内容几何，不是缺陷或属性 mask。

`outputs/research_d6/p1a_features/` 的既有 102 条 CLS 缓存采用 resize 448 后 center-crop 392；它与上述 E2-A1 letterbox 的像素几何不同。**不得把该旧 CLS 向量与 E2-A1 patch token 拼接或比较。** 当前 A-I 应由 E2-A1 DINOv2 的 CLS、patch 和 mask 同源构造所有表示。

### 2.2 P3-G1A/B/C 资产：点坐标范围和隔离

经授权的 manifest / schema 元数据核对确认：P3-G1A 的冻结特征清单有 216 个图像 ID、108 个登记组、6 个产品；DINOv2 backbone、checkpoint 和 `d6.e2.shared_spatial_tokens.v1` 与 E2-A1 一致，并使用 `d6.e2a1.canonical_rgb_letterbox.v1` 规范化流程。P3-G1A canonical manifest SHA-256 为 `ea9718641b751cd0b7ef6771d8ce017e5541645f51192069ceba29f8a3705716`，feature manifest SHA-256 为 `d9ecaf6436e793ad9765c964dc714432a3d7e54c8bd5f9820ae0f3e0e881e30c`。216 条 canonical SHA 与 feature manifest 对应无不匹配；与 E2-A1 的 102 项精确 source SHA 重叠为 0。

P3-G1B 队列中的 120 个 FIRST 图像 ID 全部能在 P3-G1A 特征清单中找到；D-cal 的 58 呈现对应 40 个唯一图像，D-eval 的 86 呈现对应 80 个唯一图像，均能与特征身份连接。这里只用 ID、组与特征元数据核对，没有使用标签值或点值。所有 216 个 G1A 候选已经用于开发侧特征处理；其中 120 个随后标注。**216 个候选、其组和可识别近重复均应排除于 D-conf。**

P3-G1B schema 有 `point_x_normalized` / `point_y_normalized`。标注代码对原图执行 EXIF transpose 后显示，并把点击位置相对该定向图像宽高归一化到 `[0,1]`。因此这些点只适用于能按 opaque ID 和 source SHA 精确对应的 P3 图像；P3 与 E2-A1 102 项的 source SHA 重叠为 0，故不能声称 P3 点覆盖 E2-A1 的 D-fit 或 D-dev。E2-A1 这 102 项现有标注点的逐项覆盖与坐标身份在本次没有重算，记为 UNKNOWN。点标注不等于完整区域真值或 mask。

G1C evaluation manifest 的 80 个唯一 D-eval ID 全部连接到 G1A 特征清单及 G1B `P3_G1A_D_EVAL` FIRST 队列；80 项均无缺失、opaque group 不匹配为 0。此处仅用于身份核对，没有使用评价标签、预测或点字段。

### 2.3 曝光、分割与兼容性限制

- 已有 D6-P1 Gate0 tape 为 240 行（120 个已曝光视角 × W/X 两协议），SHA-256 `13561809074aad72e2f13289723ccba8addc4768395480c50d3173abf66e8cc1`。两个协议各有 12 个反馈事件、12 个未来组和 24 个未来视角候选；同一 sample-key 及其所有视角不跨反馈/未来角色。
- X 的固定角色：feedback 产品为 `porcelain_doll`、`u_block`、`usb_adaptor`；future 产品为 `sim_card_set`、`toothbrush`、`transistor1`。X 的 3/3 future 产品都有正负二元视角，可定义 BA/AP，但每产品只有 4 个登记组。W 每产品各 2 feedback 组、2 future 组；只有 4/6 future 产品具备 BA 的双类别支持。保持 W 次要，不改标签来修补无定义产品。
- 所有标签曾对研究团队可见，Real-IAD 标注属于原 test 来源，现有 W/X 划分是追溯性开发协议，不是盲确认、严格零样本或独立泛化证据。产品、缺陷类型、原 good/defect、mask 和未来标签均不进入 learner。
- D4 D-fit 与 Real-IAD D-dev 的精确图像 SHA 重叠为 0；跨源近重复 UNKNOWN。D4B 已知近重复仍按簇保留。Real-IAD sample-key 只是操作性分组，不能表述为已验证的独立物理物件。
- 未来 D-conf 必须排除全部 54 个 D-fit、全部 120 个 D5R-P2 已曝光 Real-IAD 视角（含 72 个未标注视角）及其组/可识别近重复；也排除 P3-G1A 全部 216 个已特征处理候选及其组/可识别近重复。D-conf 不存在；不能为审计去打开 sealed/HOLD 数据。
- P3-G1A 216 项是另一个开发曝光集合；即使 feature schema 相同，本次不把它并入 P1 Gate0 tape。P3 opaque group 与 P1 sample-key 的跨项目组交叉身份未建立。历史 sealed/HOLD 文件级重叠 UNKNOWN。

## 3. 区域与上下文表示合同

### 3.1 固定空间尺度和坐标映射

主合同使用 E2-A1 DINOv2 的 32×32、14-pixel patch 网格。为避免按结果调尺度，预先固定：中心目标 ROI 为 3×3 patch；周边区域为同中心 5×5 patch 方框减去 3×3 ROI 的 ring。3×3 对应约 42×42 的 canonical 像素范围；5×5 外框约 70×70，外围 ring 至多 16 个 token。每个 ROI 在候选结果之前固定，不做尺度搜索。DINO patch token 已经经过全图 self-attention，因此这些是空间索引的上下文特征，不是隔离的原始像素 crop，也不是严格局部感受野。

如以后另行批准点监督，固定映射如下：对经过 EXIF transpose 的原图宽高 `W,H` 和归一化点 `(x_n,y_n)`，按半开坐标处理边界（值 1 夹到最后一个有效像素），用 manifest 中的 `resized_width/height` 和 `left/top` 映射到 canonical：

```text
x_c = left + x_n * resized_width
y_c = top  + y_n * resized_height
col = clamp(floor(x_c / 14), 0, 31)
row = clamp(floor(y_c / 14), 0, 31)
```

随后要求 `(row,col)` 落在 valid-patch mask 中；不满足就标为坐标不可用，不能绕过 mask。若以后将点用于 point-centered `z_R`，以该 cell 为中心取 3×3；边界处平移窗口以保持 3×3，再按 valid mask 过滤；若没有有效 cell 则记为缺失。当前 E2-A1 102 项的 content rectangle 全为 `[0,0,448,448]`，无 padding；未来若换图或换缓存，必须重新走 per-item manifest 的尺寸和矩形映射。P3 点可按此规则映射到 P3 自己的 canonical/cache，但本任务不把它们用于 E2-A1 的 102 项。

### 3.2 目标、上下文和预测前 Sensor 提议

所有 pooled vectors 对选中 token 先做算术平均，再 L2 normalize。空间集合只取 valid token。区域、上下文和 proposal 规则如下：

| 表示 | 定义 | 维度 |
|---|---|---:|
| `z_G_CLS` | 同源 `cls_unit` | 1024 |
| `z_G_Mean` | 全部 valid patch token 的均值并归一化 | 1024 |
| `z_R` | Sensor proposal 的 3×3 窗口内 token 均值并归一化 | 1024 |
| `z_C` | 同中心 5×5 方框排除 `z_R` 的外围 ring；再排除无效 patch；均值并归一化 | 1024 |
| `concat(z_R,z_C)` | 拼接已归一化的两向量；经固定无标签投影至 1024，再 L2 normalize | 1024 |
| `z_R-z_C` | 两个单位 pooled vectors 的有向差，不再逐样本 L2 normalize；之后使用 D-fit 统计的固定逐维尺度 | 1024 |
| `joint(z_G,z_R,z_C)` | 三向量拼接；经固定无标签投影至 1024，再 L2 normalize | 1024 |

预测前的可部署候选 ROI 固定为**同视角 patch novelty proposal**：先求 valid patch mean 单位向量 `m`，每个 patch 得分为 `1 - cosine(p_i,m)`；逐位置计算完整 valid 3×3 窗口得分均值，取最高分窗口，完全并列取 row-major 最早窗口。该 proposal 仅用当前视角冻结特征，不用属性标签、未来分数、产品、defect type 或人工点；3×3 窗口在边界不缩小，context 外框在图像边界裁切后再减去 ROI。若 `z_C` 没有有效 token，记录该表示缺失并在该表示上报告覆盖，不以零向量静默填补。

这是一个待验证的、低成本的 label-blind proposal 定义；它不是已验证的 D6 Sensor 结果，也不是 `PaperAlignedFrozenSensor` 的原 anomaly map。现有 `PaperAlignedFrozenSensor` 提供特征接口，已有 `patch_nn_anomaly_map` 需要参考特征库；本次没有核验或读取对 102 项可合法匹配的参考库。不得把“最大 patch novelty”描述为可靠擦伤定位。

### 3.3 反馈点与标签盲路径分开

**主路径 B（预测时可用）：** 每个样本先由上面的 label-blind proposal 生成 ROI，再在预测前构造 `z_R/z_C`。所有方法和 W/X 两协议使用同一 proposal 与 feature cache。

**路径 A（仅反馈揭示后可用）：** 若某个已购买反馈含有 present 位置点，点只在预测、记录预测状态、揭示四态后才可读取。点可在将来另行注册为 point-enriched 更新字段；其成本、缺点处理和所有基线的信息访问必须相同。Absent/Uncertain/N-A 没有点时不得伪造 ROI 或负区域。点字段不得改变同一查询在揭示前的预测，也不得把 future point 泄给 learner。

任何 point-oracle 特征分析都必须另标为 oracle/上限诊断，不替代主路径 B。当前缺少 E2-A1 102 项点的逐项身份与可用性复核，所以本合同的主运行不依赖人工点。

### 3.4 未纳入的表示

- **matched-normal `z_B`：DEFERRED。** 已知的 Real-IAD normal compact cache 并非已核验的同 preprocessing、同 token 几何、同源 allowlist；在合法兼容参照及许可确认前，不构造 `h-b`。`z_R-z_C` 是同视角目标/邻域对比，不等于原计划 A1 的“目标减正常参照”。
- **crop-and-rerun：BLOCKED。** 需要再次打开图像和加载 backbone；本任务未授权。
- **GT mask/监督区域框：禁止使用。** 没有 abrasion mask；valid-patch mask 仅表达输入几何。

## 4. A-I 假设与实验合同

### 4.1 可证伪假设与主对照

**筛查假设 H-A1-context：** 在相同 DINOv2 冻结 cache、同一 D-fit 初始监督、同一固定 W/X feedback tape、同一在线 Recursive Ridge 规则和同维度预算下，`z_R-z_C` 或 `concat(z_R,z_C)` 对未参与更新的后续登记组包含全球 CLS 不足以利用的 `surface_abrasion_visible` 判别信息；其效果应体现为未来产品 BA/AP 或修复/伤害相对 `z_G_CLS` 的差异，而非仅对源缺陷类型的拟合。

**预先指定主对比：** X 协议、checkpoint 12、`z_R-z_C` 对 `z_G_CLS` 的产品宏 BA；AP 为连续 ridge score 的配套排序指标。`concat(z_R,z_C)` 对 `z_G_CLS` 为一个机制次对比。`z_G_Mean`、Sensor `z_R`、Patch-MIL 和 capacity-matched joint 表示作为强控制，全部报告，不按 D-dev 结果重选 headline。失败条件包括：局部/相对表示不优于全局、收益仅由一个产品/登记组驱动、或同信息普通基线完全解释收益。即使通过，这也只说明预注册开发池的表征 headroom，不证明独立跨产品泛化。

这只筛查上下文表征的必要性；它不测试以 matched-normal evidence 为参照的完整 A1 corrective-memory 读取机制，不检验查询节约，也不授权 A2 新更新算法。

### 4.2 学习器、信息预算和控制矩阵

| 控制 / 候选 | 训练与预测定义 | 比较边界 |
|---|---|---|
| B0 No-update | 每个表示单独用同一 D-fit 二元监督初始化，之后冻结。 | 用作相同表示、相同初始化的参照。 |
| Common Ridge / Recursive Ridge | 复用现有 `RecursiveRidgeLearner`；所有表示用相同 52 个 D-fit 二元样本初始化，Uncertain/N-A 遮罩；之后只用 reveal 后的二元属性事件递归更新。 | 同一 RLS 机制用于隔离表征；固定 `λ={0.1,1,10}` 的同一小网格，全量报告，不在 D-dev 挑 λ。每个 W/X 轨迹从独立初态开始。 |
| Global CLS / Global Mean | `z_G_CLS` 与 `z_G_Mean` 输入同一 Common Ridge。 | 两者维度均 1024。 |
| Patch bag / MIL | 使用已有 E2B 的 valid-patch bag 与原 LogMeanExp 读出；只用图像级标签训练 bag score，不伪造 patch 标签。 | 作为必需的原生 MIL 控制；其读出/损失不同于 Ridge，故不能单独解释为纯表示因果对照。沿用已有注册配置，不在 D-dev 调参。 |
| Sensor-selected `z_R` | 同视角 patch novelty proposal 后的 `z_R`，输入 Common Ridge。 | 无人工点、无 source type、无 mask。 |
| `concat(z_R,z_C)` / `z_R-z_C` | 按第 3 节生成，输入 Common Ridge。 | 所有候选为 1024 维；扩大拼接表示以固定 seed 的无标签 Gaussian orthogonal projection 降至 1024，矩阵在看候选表现前生成并保存 hash。 |
| joint global/local | `[z_G,z_R,z_C]` 的固定无标签投影至 1024 后输入 Common Ridge。 | capacity-matched 控制；报告投影 seed 与 hash。 |

所有向量在 D-fit 上计算逐维均值和尺度，尺度冻结后应用于 D-dev；零方差维度的尺度设为 1。拼接投影固定为高斯矩阵 QR 得到的列正交投影，NumPy `PCG64` seed 分别为 `20261201`（2048→1024）和 `20261202`（3072→1024）；投影矩阵需在实验前保存并记录 SHA-256。RLS 的 `λ` 网格 `{0.1,1,10}` 沿用历史 P1-B 候选范围，在所有 1024 维表示上匹配；不根据任何 future label、产品或分数选取设置。阈值固定为 `0.5`，AP 使用未阈值化的原始 Ridge 分数。表示之间的初始系数不同，但标签、样本和拟合程序相同。

### 4.3 顺序、评估与可靠性

1. 每个协议/表示/λ 从相同 D-fit 规则建立初态；W 与 X 不共享在线记忆。
2. 对 tape 每个 query，先写预测、分数、模型状态摘要；再揭示该 view 的首标；仅 Present/Absent-assessable 更新。U/N-A 消耗 tape 事件但不做二元更新。
3. 仅在后续、不同 sample-key 的未来候选上评价；同组第二视角不能成为独立未来证据。未来标签只交给 evaluator，不得进入查询顺序、特征选择、更新或参数选择。
4. 报告 checkpoint `0..12`；主表固定 `X / checkpoint 12`，W 单列次要结果。指标为产品宏 BA（标明可定义产品数）、产品 AP 与连续分数支持、Repair/Harm 的分子分母、覆盖、反馈事件成本、每产品/每登记组结果。
5. Repair/Harm 按同 checkpoint B0 计算；不更新未来标签。按登记组聚类呈现不确定性，并同时给出原始计数；6 产品和最多 12 个未来组太少，区间仅作探索描述，不报确认性显著性。
6. source defect type、OK/NG、mask 仅在全部预测封存后用于 evaluator-only 混淆诊断。D-fit 中 D4B 的 scratch 6/6 Present、good 6/6 Absent 是已知捷径风险，不把源类别编码为属性真值，也不能推断整个数据集完全混淆。

## 5. 后续 A2 强对照最低合同

A-I 屏查若未被更简单基线解释，后续 A2 仍需在相同特征、D-fit、反馈字段、W/X tape、未知态处理、预测先于揭示及候选预算下，配对比较：

1. No-update。
2. Ordinary Online Logistic + bounded replay（沿用既有 P1-B 的 3 个 alpha 候选、2 个固定 seed 与相同 paid-event 缓存上限；所有设置对所有表示机会相同）。
3. Recursive Ridge / CONCIL-style analytical update（A-I 的简单强基线）。
4. Conditional / hierarchical Ridge（产品或上下文条件信息仅在明确可部署字段中可见时另开轨道；主轨不输入 product ID）。
5. Context-aware Region Prototype（只存相同已付反馈；同信息、同记忆上限和反馈顺序，不获取 point/mask 优势）。
6. CB2M：将 paper-faithful/original 及 sparse-feedback protocol-adapted 两者分开命名，披露概念离线监督与协议改造；若不能信息匹配，作为额外监督参照，不宣称精确复现。

每种方法报告容量、状态字节、每次更新和每视角推理时延、tuning 次数、反馈事件成本。不要实现 ECKC 或 contextual-centering learner；不要用增加机制挽救没有 headroom 的普通基线结果。

## 6. CPU 执行计划与 allowlist

### 6.1 输入 allowlist

若研究负责人另行授权，只能读以下缓存元数据和 **102 个注册 ID 的 DINOv2 feature arrays / valid mask**：

1. `outputs/research_d6/p2/e2a1/registered_input_manifest.csv`，SHA-256 `820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63`。
2. `outputs/research_d6/p2/e2a1/canonical_manifest.csv`，SHA-256 `0fca669b4f69ed2071b4f4c0ce8f60728c6bd0e6efe126be580f23037b748133`。
3. `outputs/research_d6/p2/e2a1/dinov2/feature_manifest.csv`，SHA-256 `3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf`。
4. 既有 W/X tape，仅按其已冻结 hash 读取身份/顺序；标签适配器必须只为已登记首标、D-fit 和被 reveal 的 query 取值。

排除：DINOv3、P3-G1A 216 项及其标签/点、其他 72 个 Real-IAD 未标注视角、图片像素、所有 anomaly/GT mask、normal compact cache、D-conf、sealed/HOLD、Probe、Mint/PCB。几何用途的 `valid_patch_mask` 只有在下述新审批明确纳入时才可读。D4B 近重复留在 D-fit 同一分析簇。历史 sealed/HOLD 重叠继续 UNKNOWN。

### 6.2 运行环境与建议命令

DINOv2 已缓存特征的 CPU 后处理推荐使用 `<CONDA_TORCH_PYTHON>`，CPU 两线程，不加载权重、不初始化 CUDA。DINOv3 只在 `<CONDA_DINOV3_PYTHON>` 环境可调用；当前 A-I 不需要 DINOv3。以下命令是**待授权、待编写 runner 的拟议接口，不是现有可执行脚本**，本任务未运行：

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$py = '<CONDA_TORCH_PYTHON>'

& $py scripts\research_d6\p1a_context\prepare_context_cache.py `
  --registered-manifest outputs\research_d6\p2\e2a1\registered_input_manifest.csv `
  --registered-sha256 820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63 `
  --canonical-manifest outputs\research_d6\p2\e2a1\canonical_manifest.csv `
  --canonical-sha256 0fca669b4f69ed2071b4f4c0ce8f60728c6bd0e6efe126be580f23037b748133 `
  --feature-manifest outputs\research_d6\p2\e2a1\dinov2\feature_manifest.csv `
  --feature-sha256 3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf `
  --backbone dinov2_vitl14_reg --roles D-fit,D-dev --expected-items 102 `
  --roi-proposal patch-novelty-max-3x3 --context-window 5 `
  --projection-seeds 20261201,20261202 --cpu --threads 2 --no-image-read `
  --read-valid-patch-mask-only --no-gt-mask-read `
  --output outputs\research_d6\p1a_context\derived

& $py scripts\research_d6\p1a_context\run_ai_ridge.py `
  --derived-manifest outputs\research_d6\p1a_context\derived\context_manifest.csv `
  --tape research_pilot\LP_W1_D5R_IMAGE_PILOT_V2_2V\p1_gate0_draft\D6_P1_WX_role_map_feedback_tape.csv `
  --protocols W,X --learner recursive-ridge --lambda-grid 0.1,1,10 `
  --threshold 0.5 --checkpoints 0-12 --cpu --threads 2 `
  --private-supervision-index outputs\research_d6\p1a_context\private\supervision_index.csv `
  --output outputs\research_d6\p1a_context\run_20261201_01
```

`prepare_context_cache.py`、`run_ai_ridge.py`、derived cache、private supervision index 均不存在或尚未创建；上面的命令不得在批准前执行。未来新代码需先静态核对身份、遮罩、无写回 future、预测封存与 evaluator 分离。DINOv2 patch arrays 约为 `102×1024×1024×4 = 408 MiB`；按 image streaming 可降低峰值内存。池化后的向量和 RLS 状态属于 CPU 小型工作集。剩余 GPU/标注预算没有可靠 ledger，记录为 UNKNOWN；本任务未消耗 GPU 或人工标注时间。

## 7. 阻断项、最小补救与下一授权

| 阻断项 | 状态 | 最小补救 |
|---|---|---|
| 当前任务没有读取缓存数组的授权 | BLOCKED | 研究负责人单独批准仅对上述 102 项 DINOv2 token/CLS/valid-mask 数组做 CPU pooling；禁止图像、mask、模型权重和 DINOv3。 |
| Context runner 不存在 | BLOCKED | 单独授权新增隔离的 `scripts/research_d6/p1a_context/` 最小 runner、synthetic leakage tests 和 Git-ignored 输出；不改现有 learner 与历史实验。 |
| E2-A1 102 项 human point 的 item-level 映射/覆盖未知 | UNKNOWN | 主路径不依赖 point。若申请 point-enriched 次轨，先由已有标注文件按 opaque ID/source SHA 生成字段覆盖清单并单独批准；不打开图像，不把 point 当 mask。 |
| matched-normal `z_B` 兼容性与授权未建立 | HOLD | 不纳入本轮。只有在 feature schema、归一化、产品/组来源、D-conf 排除和访问许可逐项核验后另行申请。 |
| 物理独立性、跨源近重复、sealed/HOLD 文件重叠 | UNKNOWN | 保持登记组措辞和现有排除规则；不打开受保护数据。不能靠当前 24 组得出确认性结论。 |
| W 的 2 个产品 BA 不可定义；X 产品仅 3 个 | INCONCLUSIVE（推断范围） | 保持原 split，报 undefined 支持；若要确认结论，需另行批准新的盲标 D-conf 数据，不在当前 P1-A 扩样。 |

**资源判断：** 102 项 DINOv2 缓存足以构造一个窄的 CPU 开发 screen；不需要新提图、不需要新标注或 GPU。由于此任务没有批准 tensor reads，也没有 runner，当前执行决定仍为 `HOLD`。此状态不是 A1 失败，亦不改变四个月计划或 A/ABMG 相对地位。

**建议的唯一下一步：** 研究负责人审批一个 D6-P1-AI bounded GO：仅允许读取本节 3 份 hash 固定 manifest 所指向的 102 项 E2-A1 DINOv2 特征数组，在 CPU 两线程生成上下文池化表示；同时授权编写独立 runner 并按冻结 W/X tape 运行 Common Ridge 开发比较。该审批明确排除原图、mask、DINOv3、P3 标签/点、额外数据、D-conf、A2 新算法及 Git commit/push。审批前停止。

## 8. 本次执行记录

- 当前分支、HEAD 已核实；未切换分支。
- 原有工作区删除项、未跟踪文件均保留；没有 `git add`、恢复、清理、训练或提交操作。
- 只新增本报告；未创建机器可读副本，因为 102 项 exact allowlist 已由现有 manifest 和 SHA 定义。
- P3 目录的访问仅限获准的 manifest / schema 元数据；注释表仅用于聚合 opaque ID 身份对应，没有展示、分析或使用标签值及逐点坐标值。没有读取像素、anomaly/GT mask 或特征 tensor。
