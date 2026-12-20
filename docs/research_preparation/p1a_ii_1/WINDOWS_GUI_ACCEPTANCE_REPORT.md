# A-II-1 Windows GUI 验收报告

**日期：** 2026-12-20<br>
**基线提交：** `3043383ccb5e7d9a85ea8fb8d1d33fa27487947b`<br>
**验收结果：** `ENGINEERING_PASS`<br>
**数据范围：** 仅既有合成图像及冻结 DINOv2 token / valid-patch mask；没有打开真实图像、真实标签、Point、真值文件或 held-out 文件。

## 结果摘要

在 Windows 上实际启动并操作双图 Tk 窗口，验证了显示、Point 录入、封存、当前回答提交、独立进程 R1 网关、Ridge 更新、重启恢复以及盲重复隔离。最终运行包含 6 个唯一合成事件和 1 次额外盲重复呈现。3 个合法二元/平局反馈进入更新（`q=[+1,-1,0]`）；3 个事件按协议跳过（无法判断、参考纹理不可确认、Point/区域无效）。盲重复只记录，不触发第二次更新。

八个验收门均通过：

| Gate | 结果 | 证据摘要 |
| --- | --- | --- |
| `GUI_RENDER` | PASS | Windows 实际渲染双图窗口；默认与最小尺寸控件均可见。 |
| `GUI_EVENT_GATEWAY` | PASS | 只由当前 GUI 回答形成事件答案；网关拒绝错误 seal、旧 revision、越序事件。 |
| `POINT_TO_FEATURE` | PASS | 独立参考实现与 GUI 的坐标及区域池化一致。 |
| `FEATURE_TO_UPDATE` | PASS | 封存的差向量与 Ridge 实际收到的 D 行一致。 |
| `SEAL_AND_REVISION_INTEGRITY` | PASS | 封存后锁定 Point/可见性；显式作废及新 revision 工作，旧 revision 被拒绝。 |
| `PERSISTENCE_AND_RECOVERY` | PASS | 在答案写入、Reveal 后、提交收据写入但确认前分别中断并恢复。 |
| `FEEDBACK_SEMANTICS` | PASS | 左强、右强、相似映射分别为 +1、−1、0；合法跳过没有数值目标。 |
| `HISTORICAL_DATA_PROTECTION` | PASS | 仅读取许可的合成开发项；真值与 held-out 文件打开计数均为 0。 |

## Windows 操作结果

- 两侧图片显示、原图尺寸查看、独立缩放和平移通过；缩放/平移后设置 Point 的坐标映射正确。
- **P1**：Point 原图坐标发生变化，但仍映射到同一目标 R 和上下文 C；关系表示保持相同是合法结果。
- **P2**：Point 移至预先确定的另一有效区域；R/C 索引集合均变化，关系向量与 P1 的最大绝对差为 `0.06087137758731842`。
- 封存前回答控件不可用；封存后 Point 与可见性锁定，允许只读缩放和平移。
- 显式作废后新 revision 可以重新封存；旧 revision 返回 `wrong_event`，无效 seal 返回 `invalid_seal`，越序请求返回 `out_of_order`。
- 故意复用旧特征与封存后篡改特征的负控均被拒绝，学习状态不变。
- 在三个中断点恢复后，首个逻辑事件仅计入一次；恢复状态与相应持久化收据一致。
- 盲重复没有继承第一次答案，不调用网关，也不改变 Ridge 状态。
- 保存了实际窗口截图和逐事件轨迹用于本地复核；这些文件留在 Git 忽略目录。

## 执行记录与限制

验收使用 `D:\anaconda3\envs\torch\python.exe`（Python 3.11.14、Tk 8.6、Pillow 9.3.0、NumPy 1.24.1）。测试只加载已缓存的合成 DINOv2 特征，不加载模型权重、不运行 CUDA、不提取特征，也不涉及训练 backbone。

最终接受运行的私有运行收据摘要：

- 合同 SHA-256：`4cbcdaf88ed234c0fc1f327c52142824199cd1132d9624564ec923a9176a64f8`
- run identity SHA-256：`703187ff95c593f25fb4f294fb5e00e12c06d1e48cbb5be21d49410a8082dcc2`
- 安全聚合 JSON SHA-256：`1953cdb646e9e75db6b0ba0b5e2b1bb6385af3f28a33c7455dd3bba1f703a13d`
- 缓存身份 SHA-256：`0415a5a57c6dfc7eb687c9c53bbc505f5dcf2cc2f3a4becd7739d9cf6366a6d4`
- 缓存 manifest SHA-256：`f6320801664d653d7dd87f932d566b77d72640b8113164c17214cf2cd5cfdfca`
- 合成来源 manifest SHA-256：`c29499da7405868e6a6a7d5d1f55365daab4171a0415160cd4ed62d707456358`
- 冻结 DINOv2 checkpoint SHA-256：`36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51`
- DINOv2 hub source tree SHA-256：`7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c`
- `r1_gui_session.py` SHA-256：`2875e5da6d950c18716bdd7caed144daf1eab7b0def8f307f5b853033730b638`
- `r1_gui_validation.py` SHA-256：`c69621de40d1c026ebc79c58aa1cf2ca3281bd7852c846d1a0a7692eb39e73ec`
- 专项测试文件 SHA-256：`01a395cfbdeb4a5cb6c888b3ca28ce23e00d57ee254bbb8f7944bdd4bcd81465`
- 专项协议测试：5/5 通过。

早期验证尝试中，测试 harness 曾有一个引用错误和窗口 teardown 警告；修正 harness 后，最终接受运行无该问题。它们没有更改原 R0/R1 记录或科学输入。完整运行收据、代码和输入清单的本地副本保留在被 Git 忽略的输出目录。

**解释边界：** 这是接口、时序、完整性和数值传递的工程证据。合成响应不验证真实人类比较是否正确，不验证真实属性学习、跨产品迁移或模型性能。真实开发试点尚未启动。
