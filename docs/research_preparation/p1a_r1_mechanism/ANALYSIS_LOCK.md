# 分析锁（归档整理版）

**实验版本：** `LP-A-I-R1-dev-v1.0`
**冻结时间：** 2026-12-16，Australia/Sydney
**基线提交：** `56056fac6c95dc6c416635c13c4f545941cf5d95`
**用途：** 已曝光开发数据上的机制筛查，不作独立确认。

归档整理版对应本地运行锁 `analysis_lock.md`，SHA-256：`5d1ccb0ff3db7976f0742e74d55ac1739d817abc9fea40059067c2c2f26862c7`。Point 子分析锁 `point_diagnostic_lock.md`，SHA-256：`c4b9e42f814a4fdf7c0be58ded9ac2b8caf51332ea96d8d41f459d0e9238b44c`。逐样本原件留在本地 Git-ignored 运行目录。

## 固定样本与方法

- 主协议只运行 X：54 张 D-fit 图像，52 个二元初始标签；12 个按原顺序揭示的反馈事件（7 Present、5 Absent）；24 个未来视角（12 Present、9 Absent、3 Uncertain），来自 12 个登记组和 3 个产品。
- 所有臂共享同一 D-fit 标准化 RC-Diff、初态、X 反馈和未来探针；阈值固定 0.5。未来视角标签不进入学习、锚点、标准化或预测。
- A0：无更新。A1：仅截距递归更新，按来源中的平方损失 Ridge 语义，`lambda=1`，截距同样受惩罚。A2：只在已经揭示的 X 二元反馈中做余弦 1-NN，同一 `(product, sample_key)` 排除，最早反馈打破并列，硬标签覆盖，无合法锚时回退 A0；不搜索距离门。A3：原 `RecursiveRidgeLearner`，`lambda=1`，按事件揭示后更新。
- 事件时序固定为当前查询和未来视角先预测并封存，再揭示本事件反馈，再更新。主端点是 `BER(A2)-BER(A3)`：产品内先按登记组平均，再按类别平均，最后对同时有正负类的产品等权平均。
- Point 固定使用同图 Point，Novelty Top-K 为 K=1/4/8；点中心区域仅在合法全有效 3×3 窗口内选择，按点到窗口中心距离、再按 row-major 打破并列。只报告几何覆盖和冻结 A3 初始读出的描述性响应。
- 不执行 W；它仅是可选的二级稳定性核查，不能替代 X。

## 运行前记录的输入指纹

| 输入 | SHA-256 |
|---|---|
| A-I representation index | `30d1b9304596af275a64146eb089949dff5df0db2b885f10ff0442aea7988281` |
| A-I `representations.npz` | `76fa889f1aca88f05b375833a20e56637e0c15d2fef8c27ec1f52751dbcc49c0` |
| A-I run configuration | `5f674ff23c265868f5752666efa847066bcca34626b014ee52ab884e778ef3ee` |
| D-fit 标签使用记录（local-only） | `af872b7f611ce703b2d0aad7c5c1a348ce9b6fff9aeeb5654d3c5a6c684fcf5d` |
| X 反馈揭示记录（local-only） | `87132fdfeac41175ef89791c602b8416bcc99b6d0b4bae0f0cd1b521a9047682` |
| 查询事件封存记录（local-only） | `06d98141f0c462a314bc9019fe77571f4071131bb486939f2a57352104a8ca6f` |
| X feedback tape | `13561809074aad72e2f13289723ccba8addc4768395480c50d3173abf66e8cc1` |
| 本地 P3 Point/G1C、ROI 与几何的指纹 | 见本地 `point_receipt_private.json`；报告不包含逐视角映射 |

## 重要来源版本差异

冻结锁原始输入表记录 `scripts/research_d6/p1b/core.py` 的 SHA-256 为 `f45aafa175dc4691ea505a2b130f01dd20d76f9987d676772d47f2ab656f9f58`。实际 Stage A 收据记录导入的 `p1b/core.py` 为 `7ea53ce8d997ffff7bd04c9a15da63b6b4b87b44f0d541a9b214c0f6040e659f`，也与任务基线工作树中的文件一致。现有 Git 文件历史没有找到前一 SHA 对应的对象，因此不能声称字节级复现了锁中记录的源码版本。另一方面，Stage A 的 13 个检查点都与已封存 A-I 分数数值吻合（最大绝对差 `4.64e-12`，预测逐项一致）。这证明本次实际轨迹与历史数值相符，不消除源码指纹来源缺口。

## 运行及资源

- 解释器：`D:\anaconda3\envs\torch\python.exe`，Python 3.11.14、NumPy 1.24.1、scikit-learn 1.3.0。
- CPU-only、CUDA 禁用、线程上限 2；未加载 DINO、未访问图像/异常 mask、未提取特征、未训练 backbone。
- 完整 X Stage A 运行时间约 0.70 秒；独立 evaluator 约 0.30 秒；限定 P3 Point 分析约 1.69 秒。点位诊断只载入 23 个获准特征束。
- 命令、源代码 SHA 与私有输出收据见主报告；所有逐样本输出留在 Git-ignored 的 `outputs/research_d6/p1a_r1_mechanism/`。
