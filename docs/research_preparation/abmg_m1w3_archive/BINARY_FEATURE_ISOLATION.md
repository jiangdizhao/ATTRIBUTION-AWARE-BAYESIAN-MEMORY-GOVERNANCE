# B-cap Binary 白名单与信息隔离

## 预测与学习可见输入

B-cap 引擎只接收强类型 `C0View` 和 `BinaryFeedback`：

- R2 原始 C0 784 位置分数图。
- 冻结 Top-32 patch ID 顺序、对应 FP32 特征及原 d_N。
- 当前查询组封存后揭示的单个 0/1 Binary 标签。
- 由组序和相机位序导出的事件位置、原始 θ0、冻结 native C1 规则及 B-cap 自己的 C1 状态。

正 Binary 更新先对完整距离准入集合 E 计算原 β(E)，再从原序取前 `min(8, |E|)` 个并保留对应 β 值。没有对截短集合重算归一化。负 Binary 候选和 C0 normal feedback 更新规则不受 K=8 影响。

## 混合收据投影与在线时序

R2 反馈收据含丰富字段。B-cap 流程对反馈日历只选择解析事件身份/组序/位置；查询时扫描时只解码事件 ID，命中当前组后才选择解析 Binary 值和必要的封条身份字段。解析结果立即投影为只含 `binary_label` 与 `position` 的 `BinaryFeedback`。Mask 路径、覆盖率、m、Mask 候选、Mask-fixed/Count-fixed 状态、Type、其他臂分数及未来 Binary 标签不会传入 B-cap 引擎。

每组先由当前 B-cap C1 为全部五视角评分，写入五条不含标签的预测行并 fsync，再写 `SEALED_BEFORE_FEEDBACK` 组封条。只有封条写完后，才读取该组原查询视角的 Binary 并更新 B-cap C1。C0 正常轨迹由 R2 已缓存的预反馈 map/candidate 输入提供；B-cap 不修改共享 C0。

B-cap 输出在两产品全局封存前不由评价器读取。独立评价程序在 global seal 后使用既有对象组级真值和 R2 的 B0、Count-fixed、Mask-fixed 连续分数。组标签只用于组级评价，不复制到五个视角。

## C0 与 C1 隔离

C0 normal memory 是每产品内所有实验臂共享的 Support 正常参考和原正常反馈更新轨迹，用于生成冻结 C0 分数图及原候选。C1 signed correction bank 是每个实验臂各自演进的有符号纠正状态，容量 1,024；缺陷 Binary 产生正锚，正常 Binary 在 C1 中产生负锚。C1 负锚不是 C0 正常记忆。

## 合成测试

运行命令：

```powershell
python -m unittest scripts.research_abmg.m1w3.test_bcap_isolation scripts.research_abmg.m1w3.test_fpr_endpoint -v
```

7 项测试全部通过，覆盖：改变/删除 Mask、m、Type 的白名单不变性；不足 8 个准入项；距离门先于 cap；β(E) 先算且被选项逐项保持；负向更新不截断；评分不修改 C0 输入；同分 ROC 阈值不拆并列块；全阴性边界可达。测试使用合成向量，不加载研究数据、研究标签、图像或 Mask。

**边界结论：** B-cap 学习/预测路径未读取其他臂的预测或更新后状态。R2 的公共输入核查及封存后评估是独立过程，不把评价参照传回 B-cap。
