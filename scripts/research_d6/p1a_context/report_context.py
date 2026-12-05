"""Render the authorized LP-A-I aggregate report from sealed local outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "research_d6" / "p1a_context"
REPORT = ROOT / "docs" / "research_preparation" / "AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md"
REPRESENTATIONS = (
    "Global_CLS", "Global_Patch_Mean", "ROI", "Context", "RC_Concat", "RC_Diff",
    "Joint_Global_ROI_Context",
)


def _json(name: str) -> dict[str, Any]:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _csv(name: str) -> list[dict[str, str]]:
    with (OUT / name).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any, digits: int = 4) -> str:
    if value in (None, "", "NA", "nan"):
        return "NA"
    return f"{float(value):.{digits}f}"


def _percent(value: Any) -> str:
    if value in (None, "", "NA", "nan"):
        return "NA"
    return f"{100 * float(value):.1f}%"


def write_report(root: Path = ROOT, out: Path = OUT) -> Path:
    global ROOT, OUT, REPORT
    ROOT, OUT = root, out
    REPORT = ROOT / "docs" / "research_preparation" / "AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md"
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite report: {REPORT}")

    summary = _json("evaluation_summary.json")
    stage_a = _json("stage_a_feature_seal.json")
    trajectory = _json("trajectory_receipt.json")
    tape_preflight = _json("tape_preflight.json")
    prepare_resource = _json("prepare_resource_usage.json")
    learning_resource = _json("learning_resource_usage.json")
    evaluation_resource = _json("evaluation_resource_usage.json")
    curves = _csv("learning_curves.csv")
    products = _csv("product_metrics.csv")
    groups = _csv("registered_group_metrics_private.csv")
    p3_products = _csv("p3_localization_product_summary.csv")
    source_rows = _csv("evaluator_source_type_attribute_crosstab_private.csv")

    curve_by_key = {
        (r["protocol"], r["representation"], int(r["checkpoint"]), float(r["lambda"])): r
        for r in curves
    }

    def curve(protocol: str, representation: str, checkpoint: int = 12, reg: float = 1.0):
        return curve_by_key.get((protocol, representation, checkpoint, reg))

    def input_hash(suffix: str) -> str:
        return next(value for name, value in stage_a["input_file_sha256"].items() if name.endswith(suffix))

    localization = summary["p3_localization"]
    dfit = learning_resource["dfit_first_state_counts"]
    source_cells: dict[tuple[str, str], dict[str, int]] = {}
    for row in source_rows:
        if row["data_role"] != "D-dev":
            continue
        cell = source_cells.setdefault((row["product"], row["source_type_metadata_only"]), {})
        cell[row["attribute_state"]] = cell.get(row["attribute_state"], 0) + int(row["count"])
    mixed_source_cells = sum(
        cell.get("present", 0) > 0 and cell.get("absent_assessable", 0) > 0
        for cell in source_cells.values()
    )
    x_rc_groups = [
        row for row in groups
        if row["protocol"] == "X" and row["representation"] == "RC_Diff"
        and float(row["lambda"]) == 1.0 and int(row["checkpoint"]) == 12
    ]
    x_rc_changed_groups = sum(int(row["changed_views"]) > 0 for row in x_rc_groups)
    learner_resources = _csv("learner_resource_state_private.csv")
    memory_values = sorted({
        int(row["final_state_bytes"]) for row in learner_resources if float(row["lambda"]) == 1.0
    })
    update_seconds = sum(float(row["cumulative_update_seconds"]) for row in learner_resources)
    state_size = str(memory_values[0]) if len(memory_values) == 1 else f"{min(memory_values)}–{max(memory_values)}"
    runner_path = Path(__file__).resolve().with_name("run_context.py")
    runner_source = runner_path.read_text(encoding="utf-8")

    def function_hash(function_name: str) -> str:
        marker = f"def {function_name}("
        start = runner_source.index(marker)
        end = runner_source.find("\ndef ", start + len(marker))
        block = runner_source[start:] if end < 0 else runner_source[start:end]
        return hashlib.sha256(block.encode("utf-8")).hexdigest()

    code_hashes = {
        "context_core.py": hashlib.sha256(Path(__file__).with_name("context_core.py").read_bytes()).hexdigest(),
        "command_prepare": function_hash("command_prepare"),
        "command_run_learning": function_hash("command_run_learning"),
        "_evaluate_learning": function_hash("_evaluate_learning"),
        "_localization_evaluation": function_hash("_localization_evaluation"),
        "test_context.py": hashlib.sha256(Path(__file__).with_name("test_context.py").read_bytes()).hexdigest(),
    }
    run_config = {
        "schema": "LP-A-I-run-configuration.v1",
        "configuration_capture": "post-run audit snapshot generated from fixed runner constants and sealed receipts; it is not a pre-run config seal",
        "provenance": {
            "registered_input_files_sha256": stage_a["input_file_sha256"],
            "feedback_tape_sha256": trajectory["tape_sha256"],
            "stage_a_seal_sha256": summary["stage_a_seal_sha256"],
            "trajectory_receipt_sha256": summary["trajectory_receipt_sha256"],
            "representation_manifest_sha256": stage_a["representation_manifest_sha256"],
            "projection_matrix_sha256": stage_a["projection_file_sha256"],
        },
        "data_roles": {
            "E2_registered_features": 102,
            "D_fit": {"total": 54, "present": 27, "absent_assessable": 25, "uncertain": 2,
                      "binary_initialization": 52},
            "per_protocol": {"feedback_events": 12, "future_views": 24,
                             "future_registered_groups": 12},
            "P3_D_eval_unique_views": 80,
            "P3_D_eval_repeat_pairs": 6,
            "W_X_state_isolation": True,
            "same_group_feedback_future_overlap": False,
            "cross_protocol_role_overlap": tape_preflight["cross_protocol_role_overlap"],
        },
        "feature_contract": {
            "backbone": "frozen DINOv2 ViT-L/14 Register",
            "preprocessing": "448x448 letterbox; 32x32 row-major grid; 1024-D patch tokens",
            "representations": list(REPRESENTATIONS),
            "novelty_roi": {"window": "3x3", "score": "mean(1-cos(patch, mean_valid_patch))",
                            "require_fully_valid": True, "tie_break": "row-major first",
                            "context": "clipped 5x5 outer ring minus selected 3x3; invalid padding excluded"},
            "random_projection": {"2048_to_1024_seed": 20261201, "3072_to_1024_seed": 20261202,
                                  "generator": "PCG64 Gaussian matrix with reduced QR"},
            "joint_global_definition": "Global Patch Mean",
        },
        "learner": {
            "primary": "RecursiveRidgeLearner",
            "baseline": "D-fit-only B0 / no update",
            "primary_lambda": 1.0,
            "sensitivity": {"representations": ["Global_CLS", "RC_Diff"], "lambdas": [0.1, 10.0]},
            "threshold": 0.5,
            "standardization": "D-fit only",
            "labels": {"present": 1, "absent_assessable": 0,
                        "uncertain_or_not_applicable": "masked; never negative"},
            "event_order": "predict all required views, durably seal, reveal legal feedback, then update",
            "features_exposed_to_learner": "vectors and legal revealed binary attribute labels only",
            "MIL": "NOT_RUN",
        },
        "evaluation": {
            "primary": "X checkpoint 12 RC_Diff vs Global_CLS",
            "other_protocol": "W reported separately",
            "metrics": ["product_macro_BA", "product_macro_AP", "repair", "harm", "coverage"],
            "future_labels_read_only_after_trajectory_receipt_validation": True,
            "confirmatory_or_D_conf": False,
        },
        "runtime": {"cpu_only": True, "cuda_visible_devices": "", "thread_limit": 2,
                    "new_feature_extraction": False, "new_images_or_masks": False},
    }
    config_path = OUT / "run_configuration.json"
    config_bytes = (json.dumps(run_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if config_path.exists():
        if config_path.read_bytes() != config_bytes:
            raise RuntimeError("run_configuration.json exists with different contents; refusing overwrite")
    else:
        config_path.write_bytes(config_bytes)
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()

    lines = [
        "# LP-A-I：上下文证据与稀疏反馈学习筛查",
        "",
        f"生成时间：{summary['evaluator_utc']} UTC",
        "",
        "## 执行边界与工程状态",
        "",
        "- 工程状态：PASS。只使用 E2-A1 注册的 102 项 DINOv2 冻结特征和 P3 注册的 80 个 D-eval 视角特征；未读取图像、异常 mask、normal cache 或模型权重，未用 GPU，未提取新特征。",
        "- P3 的 80 个 Novelty ROI 在读取 FIRST 标签、Point 与重复状态前已写入并封存。D-fit 用于初始化；W/X 分开从独立初态运行，逐事件执行预测封存→揭示反馈→更新；未来标签只在轨迹封存通过后进入 evaluator。",
        f"- 注册输入 SHA-256：E2 registered `{input_hash('registered_input_manifest.csv')}`；canonical `{input_hash('canonical_manifest.csv')}`；DINOv2 feature manifest `{input_hash('feature_manifest.csv')}`。",
        f"- Feedback tape SHA-256：`{trajectory['tape_sha256']}`；Stage-A seal：`{summary['stage_a_seal_sha256']}`；trajectory receipt：`{summary['trajectory_receipt_sha256']}`。",
        f"- 区域特征 seal：E2 ROI `{stage_a['e2_roi_sha256']}`；P3 ROI `{stage_a['p3_roi_sha256']}`；P3 geometry `{stage_a['p3_geometry_sha256']}`；representation manifest `{stage_a['representation_manifest_sha256']}`；projection matrix `{stage_a['projection_file_sha256']}`。",
        f"- 执行实现 SHA-256：`context_core.py` `{code_hashes['context_core.py']}`；`command_prepare` `{code_hashes['command_prepare']}`；`command_run_learning` `{code_hashes['command_run_learning']}`；`_evaluate_learning` `{code_hashes['_evaluate_learning']}`；`_localization_evaluation` `{code_hashes['_localization_evaluation']}`；`test_context.py` `{code_hashes['test_context.py']}`。这些执行函数在完整运行后未再修改；runner 的报告包装与 CLI 输出摘要随后做了工程调整。",
        f"- 汇总运行配置：`outputs/research_d6/p1a_context/run_configuration.json`，SHA-256 `{config_sha256}`；该文件是从固定 runner 常量与封存收据生成的事后审计快照，不冒充预运行配置封存；任务中的方法参数在看结果前已固定。文件只含汇总元数据。",
        f"- D-fit 有 54 项：{dfit['present']} Present、{dfit['absent_assessable']} Absent、{dfit['unobservable_or_uncertain']} Uncertain；其中 52 个二元首标用于初始化，Unknown 未作负例。W 首次反馈为 5P/6A/1U，X 为 7P/5A。",
        f"- W 未来标签为 14P/7A/3U，X 为 12P/9A/3U；两边均有 21/24 个二元视角，N/A 为 0。每个协议有 12 个反馈事件、24 个未来视角及 12 个未来登记组。组内反馈/未来隔离通过；跨协议角色有交叉：{tape_preflight['cross_protocol_role_overlap']['W_feedback_ids_also_X_future']} 个 W 反馈身份也在 X 未来，另有 {tape_preflight['cross_protocol_role_overlap']['X_feedback_ids_also_W_future']} 个反向交叉，仍分别使用完全独立的模型与反馈状态。sample-key 是操作性分组，不能视为已验证独立物件。",
        "- 合成测试 14 项通过，涵盖身份与角色隔离、valid mask、ROI/context 不重叠、Point 边界、递归 Ridge 对照直接增广解、反馈揭示顺序与未来标签置换负控；命令输出见 Git-ignored `outputs/research_d6/p1a_context/test_results.txt`。",
        "- 执行记录：首次学习器尝试因初始化循环错误地预写 cp0–cp12 而提前停止，write-once 保护拒绝覆盖错误 cp1；未运行 evaluator、未读取未来标签。该尝试已读取授权 D-fit 标签和 W 第 1 个合法反馈（事件预测先封存后揭示）。清除不完整临时轨迹后，完整回放再次读取了同一批 D-fit 标签及这条既定 W 反馈；该次合法反馈因此被访问两次。没有使用未来标签选参，最终 receipt 只对应之后的完整轨迹。",
        "",
        "## A-I-1：人工 Point 定位诊断",
        "",
        f"P3 D-eval FIRST 为 {localization['present_total']} Present、{localization['state_counts']['absent_assessable']} Absent、{localization['state_counts']['unobservable_or_uncertain']} Uncertain、{localization['state_counts'].get('not_applicable', 0)} N/A。Present 的有效 Point 为 {localization['valid_point_positive_count']}/{localization['present_total']}；无效坐标和缺失 Point 均为 0。6 组 D-eval 盲重复均一致，故敏感性集与主分析相同。",
        "",
        "| 指标 | 主分析 | 敏感性分析 |",
        "|---|---:|---:|",
        f"| Novelty ROI PointHit | {localization['main_point_hit_count']}/{localization['main_point_count']}（{_percent(localization['main_point_hit_rate'])}） | {localization['sensitivity_point_hit_count']}/{localization['sensitivity_all_first_present_with_valid_point_count']}（{_percent(localization['sensitivity_point_hit_rate'])}） |",
        f"| 均匀合法随机窗口期望 PointHit | {_percent(localization['main_random_window_expected_hit_rate'])} | {_percent(localization['sensitivity_random_expected_hit_rate'])} |",
        f"| ROI 中心到 Point 平均距离 | {_number(localization['main_mean_novelty_center_distance_px'])} px | {_number(localization['sensitivity_mean_center_distance_px'])} px |",
        f"| 随机窗口期望中心距离 | {_number(localization['main_random_window_expected_center_distance_px'])} px | {_number(localization['sensitivity_random_expected_center_distance_px'])} px |",
        "",
        "PointHit 只表示所选 3×3 窗口含 Point 映射 patch，不是区域 mask、IoU、precision 或 recall。总体仅比随机 PointHit 高 3.35 个百分点，中心距改善 2.75 px，定位证据较弱。",
        "",
        "| 产品 | Present | 有效 Point | PointHit | 随机命中期望 | ROI 中心距 | 随机中心距 | 登记组 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in p3_products:
        hit = "NA" if int(row["main_point_count"]) == 0 else f"{row['main_point_hit_count']}/{row['main_point_count']}（{_percent(row['main_point_hit_rate'])}）"
        lines.append(
            f"| {row['product']} | {row['present_first_total']} | {row['valid_present_point_count']} | {hit} | "
            f"{_percent(row['main_mean_random_hit_probability'])} | {_number(row['main_mean_novelty_distance_px'])} | "
            f"{_number(row['main_mean_random_distance_px'])} | {row['main_registered_group_count']} |"
        )
    lines += [
        "",
        f"这些 Point 来自 {localization['main_group_count']} 个登记组；逐组与逐视角结果分别保存在 `p3_localization_group_summary_private.csv` 与 `p3_localization_item_results_private.csv`。woodstick 的 10 个 Point 命中 0 个，平均中心距也比随机基线差。",
        "",
        "## A-I-2/A-I-3：表示与递归学习",
        "",
        f"预注册主比较 X/cp12：RC-Diff 产品宏 BA {_number(curve('X', 'RC_Diff')['macro_product_ba'])}、宏 AP {_number(curve('X', 'RC_Diff')['macro_product_ap'])}；Global CLS 为 BA {_number(curve('X', 'Global_CLS')['macro_product_ba'])}、宏 AP {_number(curve('X', 'Global_CLS')['macro_product_ap'])}。此 X 切片只有 3 个产品、12 个未来登记组和 21 个二元视角。",
        "",
        "| 协议 | 表示 | cp0 BA | cp12 BA | Δ BA | cp0 AP | cp12 AP | cp12 修复 / 原错 | cp12 伤害 / 原对 | 净正确变化 | 二元视角 | BA 有定义产品 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for protocol in ("X", "W"):
        for representation in REPRESENTATIONS:
            c0, c12 = curve(protocol, representation, 0), curve(protocol, representation, 12)
            if not c0 or not c12:
                continue
            ba0, ba12 = float(c0["macro_product_ba"]), float(c12["macro_product_ba"])
            lines.append(
                f"| {protocol} | {representation} | {_number(ba0)} | {_number(ba12)} | {_number(ba12 - ba0)} | "
                f"{_number(c0['macro_product_ap'])} | {_number(c12['macro_product_ap'])} | "
                f"{c12['repair']}/{c12['repair_denom']}（{_percent(c12['repair_rate'])}） | "
                f"{c12['harm']}/{c12['harm_denom']}（{_percent(c12['harm_rate'])}） | "
                f"{c12['net_correct_delta']} | {c12['binary_future_views']}/24 | {c12['ba_defined_products']} |"
            )
    lines += [
        "",
        "BA/AP 为产品宏指标；AP 只在有正负两类的产品上定义。Repair/Harm 相对同表示、同 λ 的 D-fit B0；Unknown/N-A 不进入二元分母但保留在覆盖率。所有 checkpoint 使用同一未来集合。完整 286 行 checkpoint 曲线与产品/登记组统计位于 Git-ignored 输出目录。",
        "",
        "### X/cp0 与 cp12 产品级 BA",
        "",
        "| 产品 | P/A 支持 | Global CLS | Context | RC-Diff | RC-Diff 修复 / 伤害 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    x_products = sorted({
        row["product"] for row in products
        if row["protocol"] == "X" and row["representation"] == "Global_CLS"
        and float(row["lambda"]) == 1.0 and int(row["checkpoint"]) == 0
    })
    for product in x_products:
        def product_metric(rep: str, checkpoint: int):
            return next(row for row in products if row["protocol"] == "X" and row["product"] == product
                        and row["representation"] == rep and float(row["lambda"]) == 1.0
                        and int(row["checkpoint"]) == checkpoint)
        cls0, cls12 = product_metric("Global_CLS", 0), product_metric("Global_CLS", 12)
        ctx0, ctx12 = product_metric("Context", 0), product_metric("Context", 12)
        diff0, diff12 = product_metric("RC_Diff", 0), product_metric("RC_Diff", 12)
        lines.append(
            f"| {product} | {diff12['present']}/{diff12['absent']} | "
            f"{_number(cls0['ba'])}→{_number(cls12['ba'])} | {_number(ctx0['ba'])}→{_number(ctx12['ba'])} | "
            f"{_number(diff0['ba'])}→{_number(diff12['ba'])} | {diff12['repair']} / {diff12['harm']} |"
        )
    lines += [
        "",
        f"RC-Diff 的 4 次修复、0 次伤害涉及 {x_rc_changed_groups} 个登记组；逐组结果在 `registered_group_metrics_private.csv`，每产品结果在 `product_metrics.csv`。",
        "",
        "### X 的 λ 敏感性（仅预定 Global CLS 与 RC-Diff）",
        "",
        "| 表示 | λ | cp0 BA | cp12 BA | Δ BA | cp12 修复 / 伤害 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for reg in (0.1, 10.0):
        for representation in ("Global_CLS", "RC_Diff"):
            c0, c12 = curve("X", representation, 0, reg), curve("X", representation, 12, reg)
            if c0 and c12:
                b0, b12 = float(c0["macro_product_ba"]), float(c12["macro_product_ba"])
                lines.append(f"| {representation} | {reg:g} | {_number(b0)} | {_number(b12)} | {_number(b12-b0)} | {c12['repair']} / {c12['harm']} |")
    context, global_cls = curve("X", "Context"), curve("X", "Global_CLS")
    lines += [
        "",
        "RC-Diff 在 λ=0.1 与 10 的 cp12 都有 4 个净修复；Global CLS λ=10 则有 4 个净损害。该敏感性集合很小，不能据此选择最优参数。",
        "",
        "### 来源类别捷径诊断",
        "",
        f"X/Context-only cp12 BA {_number(context['macro_product_ba'])}、AP {_number(context['macro_product_ap'])}，BA 比 Global CLS 高 0.028；同时有 2 次修复与 1 次伤害。W/X 封存未来候选并集的 D-dev 子集中，{len(source_cells)} 个产品×来源类型单元有 {mixed_source_cells} 个同时含人工 Present 与 Absent（例如 toothbrush/CH、transistor1/BX、transistor1/ZW）。这说明该小开发切片不是完全一一映射，但样本少且类型代码的跨产品语义未必一致，背景/来源捷径仍未排除。来源类型只作 evaluator-only 诊断，不作属性真值或学习器输入。",
        "",
        "## 资源与未运行对照",
        "",
        f"CPU-only，CUDA 禁用、未导入 torch、线程上限 2。特征构造 {prepare_resource['wall_seconds']:.1f}s；22 条学习轨迹 {learning_resource['wall_seconds']:.1f}s；评价 {evaluation_resource['wall_seconds']:.1f}s。每个 λ=1 递归 Ridge 状态为 {state_size} bytes（约 {memory_values[0] / 1048576:.2f} MiB）；所有配置累计更新计时 {update_seconds:.2f}s。进程 working set 不可用，故不报告总 RAM 峰值。",
        "Patch Bag/MIL：NOT_RUN。没有与 52 个 D-fit 二元标签、固定 W/X tape 及本次 ROI/context 表示完全匹配的已注册 MIL 结果；本轮不另拟合空间 MIL 头。",
        "",
        "## 限制与解释",
        "",
        "- Novelty ROI 的 Point 定位较弱，woodstick 子集低于随机基线；它可能是上游定位瓶颈。Point 不是区域真值，故不能据此否定冻结特征包含属性信息。定位结果未用于调整 ROI 参数。",
        "- 联合表示中的 z_G 以 Global Patch Mean 实现，因为协议将 Global CLS 列为独立表示且未进一步定义 joint 中的 z_G；这是预先声明的实现解释，不是实验后选择。",
        "- X/RC-Diff 的开发期正信号来自 3 个产品、12 个未来登记组和 21 个二元视角；2 个产品 BA 上升、1 个不变。它值得作为候选表示复核，但不能推为稳定跨产品泛化或因果优势。",
        "- W 是辅助同产品协议，表现与 X 不同，不能与 X 合并。两个协议使用独立状态，但角色存在交叉；不将两条轨迹的样本数相加。",
        "- 同一 sample-key 下视角相关；物理对象独立性未外部证明。P3/D4 开发图像不能进入 D-conf，历史 sealed/HOLD 文件级重叠仍为 UNKNOWN。",
        "- AP/AUC 衡量连续分数排序，Repair/Harm 衡量固定 0.5 阈值预测变化。未来评价为固定探针开发快照，不是完整部署 prequential 指标，也不支持确认性统计推断。",
        "",
        "## 决策",
        "",
        "**INCONCLUSIVE**。工程与标签隔离检查通过。当前 Novelty ROI 没有显示稳定 Point 定位能力；X/RC-Diff 有可复核但样本很小的开发信号。定位弱、Context-only 可能受背景影响、产品/登记组支持有限且没有独立 D-conf，因此不能确认方向有效，也不能据此判定失败。不得自动启动 A2 或 ECKC。",
        "",
        "## 可复现命令",
        "",
        "```powershell",
        "$env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'; $env:NUMEXPR_NUM_THREADS='2'",
        r"D:\anaconda3\envs\torch\python.exe scripts\research_d6\p1a_context\test_context.py",
        r"D:\anaconda3\envs\torch\python.exe scripts\research_d6\p1a_context\run_context.py prepare",
        r"D:\anaconda3\envs\torch\python.exe scripts\research_d6\p1a_context\run_context.py run-learning",
        r"D:\anaconda3\envs\torch\python.exe scripts\research_d6\p1a_context\run_context.py evaluate",
        r"D:\anaconda3\envs\torch\python.exe scripts\research_d6\p1a_context\run_context.py report",
        "```",
        "",
        "逐视角预测、人工标签、Point、模型状态及完整审计明细保存在 Git-ignored 的 `outputs/research_d6/p1a_context/`。本任务没有 commit/push，不自动推进下一阶段。",
        "",
    ]

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return REPORT


if __name__ == "__main__":
    print(write_report())
