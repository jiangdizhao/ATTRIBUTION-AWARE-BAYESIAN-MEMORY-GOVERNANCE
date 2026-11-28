# G1C 合成隔离负控

日期：2026-11-28

测试命令：

```powershell
D:\anaconda3\envs\torch\python.exe -m unittest discover -s tests/research_d6 -p test_p3_g1c_negative_control.py -v
```

结果：**3 项通过**。

## 测试内容

1. 合成 120 个身份、216 条无标签分数、H12 记录和五个旧锚，在新 Python 子进程中运行实际 `stage_a_predict.run()`。子进程审计钩子拒绝打开两份合成 D-eval 真值文件；Stage A 成功完成，证明该 runner 在此夹具中没有读取 evaluator 真值。
2. 从已生成的合成 Stage A 预测取前四条（`[0, 0, 1, 1]`），保持预测文件不变，将合成 evaluator 真值从 `[0, 0, 1, 1]` 换成 `[1, 0, 1, 1]`。重算准确率从 1.00 变为 0.75，混淆计数随之变化；合成 Stage A 文件字节和 SHA-256 完全不变。
3. 验证并列分数下 AP 与 ROC-AUC 的合成边界值均为 0.5，并检查 Stage A / Stage B 源码不包含标注 CSV 或 D-eval 评估输入路径。

真实 G1C Stage A 预测文件在这轮合成测试前后的 SHA 都为：

`c86651f769b08e955bfc6dca1690254b1e58216f4f162417f5f2f2962ed07cae`

测试只证明阶段接口隔离和 evaluator 对真值变化会响应；它不验证模型有效性、真实 D-eval 标签正确性或统计显著性。合成文件仅存在于临时目录，没有写入正式标注或真实预测。
