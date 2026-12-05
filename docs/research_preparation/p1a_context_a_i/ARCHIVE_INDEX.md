# Direction A — P1-A / A-I Archive Index

归档索引建立于 2026-12-06。此日期是归档日期，不是实验日期。P1-A 准备报告标注日期为 2026-12-01；A-I 报告记录的实验/报告日期为 2026-12-02。

## 状态与范围

- **P1-A:** `CONTRACT_PREPARED / FEATURE_DERIVATION_HOLD` 是准备报告当时的状态。随后 A-I 获准复用已有特征缓存进行 CPU 开发实验；这不表示重新提取特征或解除确认集限制。
- **A-I:** `INCONCLUSIVE`。工程检查通过，结果是小样本开发证据；不是独立确认，也不能作为跨产品泛化的确认结论。
- **Backbone:** E2-A1 有 DINOv2 与 DINOv3 缓存及各自身份摘要；A-I 实际只使用 DINOv2。DINOv3 未进入本次学习实验。
- **特征接口:** DINOv2 空间特征使用 448 letterbox、32×32 patch grid、1024 维 patch token 与几何 valid-patch mask；valid mask 不是属性或缺陷 mask。A-I 使用预先固定的 Novelty ROI、context ring 和七种表示。
- **数据角色:** D-fit 54 张（27 Present、25 Absent-assessable、2 Uncertain；52 张用于二元初始化）。W 与 X 各有 12 次反馈事件、24 个未来候选视角和 12 个登记组；W 为同产品异组协议，X 为反馈产品与未来产品分离的协议。协议内同一登记组不跨反馈与未来评价。X 未来评价涉及 3 个产品，W 有 4/6 个产品的产品宏 BA 可定义。登记组不等同于已证明独立的物理物件。
- **评价边界:** A-I 是按 checkpoint 评估固定未来探针的开发性快照，不是完整部署流 prequential 评价。D-conf 未访问；历史 sealed/HOLD 文件级重叠仍为 UNKNOWN。不得将 P3 诊断结果或开发评价称作确认证据。
- **定位集与学习集:** Global Novelty Top-1 定位诊断使用 P3 的 80 个 D-eval 视角；属性表示与学习使用 E2-A1 的 102 项特征。两者不是同一图像集合，不能作逐图定位—学习归因。
- **对照:** 本次实际运行 B0 No-update 与 Recursive Ridge；MIL 为 `NOT_RUN`，没有匹配的已注册 MIL 结果。
- **A-I-R1:** `PROPOSED / NOT_RUN`。未找到独立 Hypothesis Contract、Top-K/面积匹配、同图像定位—学习、Intercept-only 或同监督比较的计划/实现文件。

## 记录缺口

- 完整 `run_context.py` as-run 字节快照不存在。本归档保存的是当前版本；报告记录实验核心函数哈希，并说明 runner 的报告包装与 CLI 摘要在运行后改过。当前脚本 SHA 不代表历史完整 runner SHA。
- `run_configuration_postrun.json` 是从固定 runner 常量与封存收据生成的**运行后配置审计快照**，不是预注册配置封存。
- A-I 没有完整的运行时依赖版本快照。报告记录使用的解释器环境路径，但不应据此声称每个包版本均被锁定；本归档报告副本把本机 Conda 解释器绝对路径替换为 `<CONDA_TORCH_PYTHON>` 或 `<CONDA_DINOV3_PYTHON>`；准备报告中的 3 处元数据硬换行改用 Markdown 反斜线表示，保留显示效果以通过空白检查。
- 原始标注、逐样本/逐事件预测、反馈记录、特征张量和完整轨迹收据仍在本地受控目录，不在本归档中。

## 归档文件来源与 SHA-256

下表对报告列出原始本地来源 SHA 与安全归档副本 SHA。其余列出归档文件 SHA；对从 ignored 输出复制的文件，归档副本与源文件逐字节一致。

| 仓库相对路径 | 来源 | 来源 SHA-256 | 归档 SHA-256 |
|---|---|---|---|
| `P1A_CONTEXTUAL_EVIDENCE_PREPARATION.md` | `docs/research_preparation/P1A_CONTEXTUAL_EVIDENCE_PREPARATION.md` | `524427444264c21d9b1e3a986777ac6f2e9999c98d62877bf42bffe21fa66f51` | `c60edea5c78a4fe5f519d04b685ff43e44eebba725c3830cf1e54fbf3f0e3fe9` |
| `AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md` | `docs/research_preparation/AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md` | `5627c8201192fb749a169a9c4498f15d15ffed047e3f94c80f6c440aa03803b7` | `80f1ecfc97fcec97f8fc2ff625c8990588ca088367d96689ff5dce3110086c3c` |
| `learning_curves.csv` | `outputs/research_d6/p1a_context/learning_curves.csv` | `2fdca1a1fc15514797405b373ff952b21fcdd0add880449065b31d43a9d121d8` | `2fdca1a1fc15514797405b373ff952b21fcdd0add880449065b31d43a9d121d8` |
| `product_metrics.csv` | `outputs/research_d6/p1a_context/product_metrics.csv` | `2977873477d40cca66a8a3d31a88a18e8e38d1b9804831f851c2305981c0690a` | `2977873477d40cca66a8a3d31a88a18e8e38d1b9804831f851c2305981c0690a` |
| `localization_product_summary.csv` | `outputs/research_d6/p1a_context/p3_localization_product_summary.csv` | `5fbdc02a52cb66dca5536b606b2d2e6882f37d2534549c60e0d56ce09ad9923f` | `5fbdc02a52cb66dca5536b606b2d2e6882f37d2534549c60e0d56ce09ad9923f` |
| `future_state_counts.csv` | `outputs/research_d6/p1a_context/future_state_counts.csv` | `5234d4447852aad34b85fe45ab2ec1f35018b0981a300d25685565f2064fd15b` | `5234d4447852aad34b85fe45ab2ec1f35018b0981a300d25685565f2064fd15b` |
| `test_results.txt` | `outputs/research_d6/p1a_context/test_results.txt` | `cc1542747befaf337e17ca494f0c1658c6cb12e5f782f033ec24b4caef8aa4c1` | `cc1542747befaf337e17ca494f0c1658c6cb12e5f782f033ec24b4caef8aa4c1` |
| `run_configuration_postrun.json` | `outputs/research_d6/p1a_context/run_configuration.json` | `5f674ff23c265868f5752666efa847066bcca34626b014ee52ab884e778ef3ee` | `5f674ff23c265868f5752666efa847066bcca34626b014ee52ab884e778ef3ee` |
| `feature_seal_summary.json` | `outputs/research_d6/p1a_context/stage_a_feature_seal.json` | `4a7e309e44319a6edd989fd22ccbba1d6f0e8d164a9b1cff6d3329be2a109a1e` | `4a7e309e44319a6edd989fd22ccbba1d6f0e8d164a9b1cff6d3329be2a109a1e` |
| `scripts/research_d6/p1a_context/__init__.py` | same path | `962bf71328bdd85299e5421da92fe496b393d25e057d953108124cc4a162b471` | same |
| `scripts/research_d6/p1a_context/context_core.py` | same path | `6a00cc06abf220ba32c535c623d3b0ec0d698508df99976baba93211a21a1c4c` | same |
| `scripts/research_d6/p1a_context/run_context.py` | same path; current saved version | `782e333341784a24726e46b0769b127e725ade9c141444b49536ae4780fd5610` | same |
| `scripts/research_d6/p1a_context/report_context.py` | same path | `07110ffb76829ddd36a8985512b0d4ff1d66554a662e911971e2469d01da34ec` | same |
| `scripts/research_d6/p1a_context/test_context.py` | same path | `af6e770c98e650d8aab116096f5b82a078aee6b7df214b09a278af37fcd2ba3f` | same |

报告中记录的运行核心函数哈希：`command_prepare` `61459fc43ef27f5818744dceab02ad064eaaba8dff1f9443ff240373e4d298a5`；`command_run_learning` `2cd7252d19a3fd4195984c045923c8876a8d3360e38ded764fe1f51fdd163877`；`_evaluate_learning` `988d4e3a16e9a179593904865dab42cb42c38b8e0ce15df778c0fd8d274b5b6f`；`_localization_evaluation` `7dd36924d6be7c734e774c7aae8191158dbbde28dcfe51cdcfe9c2945c9269d1`。这些函数哈希来自实验报告，不等同于完整 runner 文件哈希。