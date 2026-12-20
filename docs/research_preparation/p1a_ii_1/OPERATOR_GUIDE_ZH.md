# A-II-1 操作说明（中文）

## 当前状态

A-II-1 合成 Windows 验收为 `ENGINEERING_PASS / READY_FOR_OWNER_REVIEW`。这不代表真实开发样本授权已经生效。真实数据队列尚未准备或启动，不能将合成测试运行目录改作真实标注目录。

## 可复跑的合成验收命令

在 PowerShell 仓库根目录中执行以下形式的命令；`$SourceRun` 必须指向已有的本地 R0 合成运行目录，不能指向真实数据。输出目录必须是新的 Git 忽略子目录：

```powershell
$Python = 'D:\anaconda3\envs\torch\python.exe'
$SourceRun = '<本地已有的 R0 合成运行目录>'
$RunDir = 'outputs\research_d6\p1a_ii_1\run_<新且唯一的运行名>'
& $Python scripts\research_d6\p1a_ii_feedback\r1_gui_validation.py --source-run $SourceRun --run-dir $RunDir
```

已实际使用同一入口和解释器完成 Windows GUI、R1 gateway 与恢复验收。该命令会显示合成图像；它不是真实样本标注启动命令。

## GUI 事件顺序

1. 检查当前左右合成图并分别设置 Point、参考纹理可见性。
2. 点击 Seal。检查封存完成后 Point/可见性锁定，再进行比较。
3. 提交当前 GUI 比较。网关只接受与当前事件及 seal SHA 对应的一次回答。
4. 仅在收到持久化更新/合法跳过的确认后进入下一项。
5. 若还未提交回答且输入必须改变，使用带原因的显式 Void，再对新 revision 重新封存。旧 revision 不可提交。
6. Repeat 是盲重复呈现，不复用旧回答且不更新 Ridge。

`left_stronger`、`right_stronger`、`similar` 对应 `q=+1,-1,0`。无法判断、参考纹理不可见或区域无效是合法跳过，不转成负例或平局。

## 已知限制

- GUI 接入的是 R1 事件隔离与 Pairwise Ridge，当前验收只证明软件行为。
- 真实队列、真实图像来源及真实标注权限尚未在本轮建立。
- 开始真实开发试点前，研究负责人需要另行确定并授权有限样本清单与相应隔离条件；本轮不自动开始 A-II-2。
