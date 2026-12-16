# M1-W2-R1 私有重放缓存合同

## 本机缓存位置及性质

完整本地运行输出保存在被忽略的 `outputs/research_abmg/m1w2_r1/20261216_01/`。这一路径中的预测、标签关联、查询事件、Mask、特征、C0/C1 状态、快照和原始关联键均为 local-only，不得复制进 Git。

## 可恢复内容

每个产品的私有缓存至少包括：

- 测试和 C64 FP32 特征图、Support 增强特征及带 SHA-256 的 manifest。
- 每视角 C0 基础分数图，原始 Top-32 patch ID 顺序、特征、`d_N` 与分数；Top-32 外的最大基础分数和位置。
- 每个原始查询事件的私有 tape 对应、反馈时间、Binary 与已查询 Mask 引用。Mask 仅在原事件预测封存后读取。
- 共享 C0 normal bank、正常更新 writer、四个独立 C1 signed correction bank、触发点阈值状态、`β(E)` 和逐事件写入结果。
- 每 16 次反馈一次的完整 C0/C1/writer 状态快照、更新和校准收据，以及最终 group seal 和逐视角预测封条。
- 聚合评价及重建验证收据；私有版本不进入仓库。

## 校验及重用

在授权缓存仍在原本机目录时，可用仓库中的验证器重算文件哈希、shape/dtype、封条计数并恢复全部 18 个检查点：

```powershell
& 'D:\anaconda3\envs\torch\python.exe' `
  'scripts\research_abmg\m1w2_r1\validate_m1w2_r1_cache.py' `
  --run-root '<local-only outputs\research_abmg\m1w2_r1\20261216_01>' `
  --vendor-root '<pinned vendor snapshot>'
```

验证已通过：20 个缓存文件、103,151,615,084 bytes、18 个状态快照。该流程不加载 DINO，不重建特征，不执行反馈重放，也不读取标签、Mask 或 Type。

只需重新导出公开安全聚合时，执行：

```powershell
& 'D:\anaconda3\envs\torch\python.exe' `
  'scripts\research_abmg\m1w2_r1\summarize_m1w2_r1_public_aggregates.py' `
  --run-root '<local-only outputs\research_abmg\m1w2_r1\20261216_01>' `
  --archive-root 'docs\research_preparation\abmg_m1w2_r1_archive'
```

聚合导出器要求全局封存状态有效，仅输出产品、实验臂和反馈机制汇总；逐行键仅在内存中用于合计，不写入 JSON。

## 边界

- 本地缓存足以复核和恢复本次 R2 四臂流；继续执行同一封存分析不需要重新编码或读取原始图像。
- 本次不是严格旧 R1 重现。若未来要认证逐位/原始数值 R1 重现，还需旧运行的身份一致原始特征、Support bank、候选顺序、C0/C1 初态与更新输入及其原始数值状态收据。本次保存的新缓存不能倒推出旧的缺失字节状态。
- 该比较固定 `β(E)` 的生成规则并按位置抽取系数，但位置选择会改变实际系数和、强度门通过数、C1 容量竞争和状态轨迹。因此它估计预注册的固定规则空间增量，不识别“强行令两组实际写入总强度完全相同”的另一个反事实。
- `B-count-fixed` 使用由合法 Mask 揭示数量 `m` 的诊断对照；该臂不是独立可部署的纯 Binary 算法。
