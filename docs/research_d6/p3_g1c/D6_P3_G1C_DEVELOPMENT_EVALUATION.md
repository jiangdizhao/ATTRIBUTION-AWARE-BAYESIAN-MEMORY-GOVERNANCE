# P3-G1C 开发性评价结果

日期：2026-11-28  
分支：`stage3-eg-famar-execution`  
执行 HEAD：`c47c3b42b981eb66ca9331ac3853e977c86e5425`  
状态：**`G1C_COMPLETE_DEV`**（开发集结果；不代表独立确认）

## 结论

冻结的 H12 + 五个历史 X 纠正锚点，在本次 D-eval 的 **G+C** 臂上产生了有限的跨产品改善：两个原本错误的视角被改对，均来自负锚，位于同一目标产品的两个不同登记组；未观察到对 H12 原正确视角的损害。**L+C 没有改变任何类别；G 与 L 按 D-cal 规则选择 Never Reuse。** 这支持“有条件的纠正复用在少数新产品实例上可能有效”，不支持稳定、普遍的跨产品增益，也不证明置信门本身的因果作用。

人工属性有足够的开发性正负支持：D-cal 两个产品均有正负例；D-eval 四个产品中三个有正负例。D-eval 盲重复为 6/6 一致，合并 D-cal 后为 23/24。样本仍只有 40 个登记物件组、单一标注者，且 `zipper` 没有 Present，不能把重复率视为专家间一致性或客观真值保证。

## 输入与隔离核验

| 检查项 | 结果 |
|---|---|
| 当前分支与 HEAD | 与任务预期完全一致；未切换分支或重置 |
| 人工标注授权 | 独立 `annotation_authorization.json` 为 `APPROVED`，其输入冻结收据 SHA 匹配；较早的 freeze receipt 保留其“尚无标注授权”历史状态 |
| G1B 队列 | 120 个唯一图像、144 次呈现；120 个 `FIRST`、24 个 `REPEAT` |
| 标注记录 | D-cal 58 条 / 40 个唯一视角；D-eval 86 条 / 80 个唯一视角 |
| 完整性 | 缺行、额外行、非法/空状态、重复 presentation ID、身份或角色错配均为 0；时间记录 144/144 与标注行相符 |
| 私有快照 | 32 个输入文件复制并逐文件 SHA-256 核验；快照 SHA：`955456c62a9ac4a91d2846501541f18840626c4be3aec388a7e93d87f75a70cc`；之后原始文件仍为 32/32 未变化 |
| Stage A / Stage B | Stage A 120 条无标签预测 SHA `c86651f769b08e955bfc6dca1690254b1e58216f4f162417f5f2f2962ed07cae`；Stage B 80 条 D-eval 预测 SHA `c78250fed0ef24088d10d5758cb27b3f7d18d722d1b1e6f6ddfca2b5b70f2c57` |
| 受保护数据 | 未访问 D-conf、旧 sealed/HOLD、GT mask、图像像素；旧保护集逐文件交集继续为 `UNKNOWN` |

身份和时间复核发现：原 G1B exposure ledger 的 120 行都写着 `g1b_human_presentation_status=NOT_PRESENTED`，但对应队列、标注行与显示时间完整证明这些呈现实际发生。未改原 ledger；新增私有 `exposure_reconciliation.csv` 记录实际状态。原 G1A 开发曝光为 120/120 `NEW_STUDY_DEV_EXPOSED`。本次 120 个源 SHA 与路径各自唯一，无文件级精确重复；未对图像运行新的近重复检测。60 个登记组中每组两个视角，组是操作性分组，不等于已证明的物理独立对象。

队列中有 10 个 `REPEAT` 排在相应登记 `FIRST` 之前；实际 `first_displayed_utc` 也显示 10 张图像先展示了 repeat。时间戳完整。按“实际最早显示”重算的 D-eval 标签与登记 `FIRST` 标签没有任何差异，H12/记忆臂指标也完全相同；主结果仍按预登记的 `FIRST` 角色计算。

## 人工属性支持与内部一致性

四态数字均使用登记 `FIRST`，重复呈现不重复计入支持量。

| 分区 / 产品 | 登记组 | Present | Absent | Uncertain | N/A |
|---|---:|---:|---:|---:|---:|
| D-cal · toy_brick | 10 | 5 | 13 | 2 | 0 |
| D-cal · usb | 10 | 7 | 11 | 2 | 0 |
| D-eval · switch | 10 | 10 | 10 | 0 | 0 |
| D-eval · terminalblock | 10 | 3 | 17 | 0 | 0 |
| D-eval · woodstick | 10 | 10 | 9 | 1 | 0 |
| D-eval · zipper | 10 | 0 | 19 | 1 | 0 |

D-eval 合计 23 Present、55 Absent、2 Uncertain、0 N/A；二元评价支持为 78 个视角。Present 的 23 条记录均有位置标记。`zipper` 缺少 Present，故其 BA、FNR、AP 与 AUROC 均不可定义。

24 对同一标注者盲重复中，23 对四态一致（95.8%）：D-cal 17/18，D-eval 6/6。唯一分歧为一对 `absent_assessable → present`，发生在 D-cal；D-eval 没有重复分歧。这只是小样本的标注者内部稳定性。

修订日志有 41 条实际保存的变更（D-cal 19、D-eval 22），每条均有原因，且每条 previous/new revision 与记录字段一致、当前 CSV revision 不落后。跨多条变更记录有 4 处 revision 链不连续；G1B annotator 代码表明，不改变标注字段的保存也会增加 revision，但不会写入 correction log。因此该日志不能重建每次保存或未保存的主观判断。变更方向合计：Absent→Present 10、Present→Absent 8、Present→Uncertain 5、Uncertain→Absent 5、Uncertain→Present 4；其余 9 条为相同状态的保存记录。修订记录时间距上次保存的中位数约 5,152 秒。理由主要涉及排除擦伤/划伤、比较后澄清以及线状纹理的视觉不确定性。

D-eval 不确定标签与模型连续信号的中位数为描述性对照：

| 首次标签 | n | median abs(H12 logit) | median G 距离 | median L 距离 |
|---|---:|---:|---:|---:|
| Present | 23 | 1.012 | 0.1532 | 0.1751 |
| Absent | 55 | 1.303 | 0.1612 | 0.1787 |
| Uncertain | 2 | 1.206 | 0.1931 | 0.2030 |

Uncertain 仅有两条，不能据此推断可靠关系。按实际显示时间分四段后，D-cal Present 占二元判断比例依次为 21.4%、41.7%、38.5%、28.6%；D-eval 为 14.3%、35.0%、47.6%、18.2%，不是单调趋势。D-eval 第三段的 medium/low confidence 也稍多；这是展示顺序的描述，不是标注者学习改善或因果效应。登记 FIRST 的中位累计标注时间为 D-cal 20.0 秒、D-eval 22.8 秒。

标注者曾在正式判定前浏览多个样本并逐步形成口径；本轮标准形成依赖这批图像，未记录的认知变化不可恢复。上述结果不能支持专家间一致性或客观真值声明。

## D-cal 校准与 D-eval 结果

置信门沿用旧 X 反馈查询揭示前绝对 H logit 的中位数 **2.3848505**（12 个事件）；没有用 G1A Stress 中位数替代。五个锚点为 2 正/3 负，来自 `porcelain_doll`、`u_block`、`usb_adaptor`；与 D-eval 的 `switch`、`terminalblock`、`woodstick`、`zipper` 四个产品互斥。D-cal 产品为 `toy_brick`、`usb`。D-cal 两个完整产品都有 Present/Absent，H12 原错与原对支持也均非零。阈值目标为组内等权后产品等权：在产品等权 Harm ≤0.05 的有限候选中最大化 Repair；没有正修复时选 Never Reuse。

| 臂 | D-cal 选择 | 产品等权 Repair | 产品等权 Harm |
|---|---|---:|---:|
| G | Never Reuse（无正修复候选） | 0 | 0 |
| G+C | 距离 ≤ 0.1342711 | 0.02778 | 0 |
| L | Never Reuse（无正修复候选） | 0 | 0 |
| L+C | 距离 ≤ 0.1465841 | 0.02778 | 0 |

G1A H12 原头连续 logit 阈值为 0。D-eval 的产品统计：

| 产品 | P/A/U | H12 BA | H12 FPR | H12 FNR | G+C BA |
|---|---:|---:|---:|---:|---:|
| switch | 10/10/0 | 0.600 | 0.100 | 0.700 | 0.600 |
| terminalblock | 3/17/0 | 0.500 | 1.000 | 0.000 | 0.559 |
| woodstick | 10/9/1 | 0.450 | 1.000 | 0.100 | 0.450 |
| zipper | 0/19/1 | NA | 0.158 | NA | NA |

H12 合并混淆计数为 TP=15、TN=25、FP=30、FN=8；78 个二元评价视角，micro BA=0.5534、FPR=0.5455、FNR=0.3478。产品宏 BA 为 0.5167（3/4 产品可定义）。AP=0.3796、AUROC=0.5478 只针对 H12 原始连续分数。

| 记忆臂 | 覆盖 | H 原错中修复 | H 原对中损害 | 净正确变化 | pooled BA / 产品宏 BA |
|---|---:|---:|---:|---:|---:|
| G | 0/80 | 0/38 | 0/40 | 0 | 0.5534 / 0.5167 |
| G+C | 8/80（6 同类、2 翻转） | 2/38（5.3%） | 0/40（0%） | +2 | 0.5715 / 0.5363 |
| L | 0/80 | 0/38 | 0/40 | 0 | 0.5534 / 0.5167 |
| L+C | 6/80（全部同类） | 0/38 | 0/40 | 0 | 0.5534 / 0.5167 |

G+C 的两次修复都在 `terminalblock`，来自两个不同登记组，使用的都是负锚；没有看到正锚改对 H12 原错的案例。其余 6 次复用类别未变。L+C 的 6 次复用也全部未改变类别。G/L 由于校准目标选择 Never Reuse，与 H12 逐项一致。所有记忆臂都只硬覆盖类别，没有连续分数修正，因此不得宣称 AP/AUROC 改善。结果不涉及主动查询节约，也不证明未来物件或产品总体性能。

G+C 每个唯一目标组均只包含两个视角；两次修复分属两个组和一个产品。80 个视角不是 80 个独立物件。最差有定义产品为 woodstick（BA=0.45）；该产品没有被记忆臂改善。此小样本中没有观察到错误传播，但不能据此证明风险受控。

| D-eval 分层 | 视角 / 登记组 | P/A/U | H12 BA | G+C BA | G+C 修复/损害 | G+C 复用 | L+C 修复/损害 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Representative | 48 / 24 | 15/32/1 | 0.4698 | 0.4854 | 1/0 | 4 | 0/0 |
| Stress | 32 / 16 | 8/23/1 | 0.6984 | 0.7201 | 1/0 | 4 | 0/0 |

G+C 的两次修复分别落在这两个分层、各一个登记组。Stress 层是按 H12 置信度和旧锚距离的预注册规则选出的开发压力样本，不是自然抽样总体；两层数字仅作描述。

### 官方来源类型：仅作解盲诊断

类型代码从已选图像的公开路径名解析，未假设代码语义；没有将其用作属性真值、反馈或阈值输入。

| 来源类型代码 | 人工 Present | 人工 Absent | 人工 Uncertain | 总数 |
|---|---:|---:|---:|---:|
| OK | 9 | 28 | 1 | 38 |
| NG_AK | 3 | 3 | 0 | 6 |
| NG_HS | 6 | 2 | 0 | 8 |
| NG_QS | 2 | 13 | 1 | 16 |
| NG_ZW | 3 | 9 | 0 | 12 |

不同来源类型内部存在多种人工属性状态，且 OK 来源有人工 Present。这与“属性就是 defect type/正常异常标签”的等同关系不符，但这是按 G1A 角色选择的开发样本，不代表自然发生率，也不验证属性真值本身。

## 隔离与方法学限制

- 所有 120 张已标注图像、60 个登记组、相关同组视角与可识别的 SHA 精确重复必须排除出未来 D-conf。未访问旧封存/保护清单；与全部历史集合的文件级交集仍是 `UNKNOWN`，不能写成“已证明无重叠”。
- G1B 的 4 条 D-cal 标注行在 Stage A 运行前，曾因检查 CSV 字段而意外显示在终端。本次立即记录了该流程偏差；D-eval 标注内容在 Stage B 封存前没有显示。Stage A 独立进程只接受 G1A 角色、无标签分数、H12 历史与旧 X 反馈，不读取任何 G1B 标注文件，Stage B 也没有标注文件路径。因此预测字节仍为标签隔离结果，但不能声称整个操作者流程完全盲法。
- 校准初次代码将 CSV 数字作为字符串比较，所得 `dcal_thresholds.json` 作废且保留；修正后的 `calibration_r2/dcal_thresholds.json` 才用于 Stage B。早期 evaluator 的空失败目录及 r2/r3 元数据修正输出也保留；最终指标取 `evaluation_r4/`，预测与数值结果未随这些元数据修正改变。
- 本轮未训练模型、未提取特征、未加载 DINO/调用 GPU、未打开新图像或 mask，也未运行 D-conf。

## 可复核文件与命令

代码位于 `scripts/research_d6/p3_g1c/`；合成隔离测试为 `tests/research_d6/test_p3_g1c_negative_control.py`。逐样本标注、预测、锚点映射、校正原因、暴露对账与所有 SHA 记录都在 Git-ignored 的 `outputs/research_d6/p3_g1c/run_20261128_01/`。

使用解释器 `D:\anaconda3\envs\torch\python.exe`：

```powershell
$py = 'D:\anaconda3\envs\torch\python.exe'
& $py scripts/research_d6/p3_g1c/snapshot_audit.py
& $py scripts/research_d6/p3_g1c/stage_a_predict.py
& $py scripts/research_d6/p3_g1c/calibrate_dcal.py
& $py scripts/research_d6/p3_g1c/stage_b_predict.py
& $py scripts/research_d6/p3_g1c/evaluate_g1c.py
& $py -m unittest discover -s tests/research_d6 -p test_p3_g1c_negative_control.py -v
```

输出文件使用不可覆盖路径；从新运行复现时须使用新的运行目录并重新审阅输入 SHA。没有执行 Git commit/push。当前结果支持有限的、开发集层面的负锚跨产品纠正复用；其余结论受单人标注、产品样本、同组视角相关、D-cal 操作者提前见到少量标签以及未解决历史文件重叠限制。
