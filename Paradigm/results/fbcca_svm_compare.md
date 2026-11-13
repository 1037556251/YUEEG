# FBCCA MAX 与 SVM 离线对比

结果来自离线数据，不代表在线有效性。

- 数据文件：`E:\bci\YuEEG\Paradigm\data_save\ssvep_training_data.npz`
- 数据形状：(121, 6, 1750)；采样率：500 Hz；目标频率：[6, 6.67, 10, 8.57]
- 总试次数：121；每类样本数（目标索引）：`{"0": 30, "1": 30, "2": 30, "3": 31}`
- 随机种子：20261110；分层外层折数：5；调参内层折数：最多 5
- 搜索范围：C=(0.1, 1.0, 10.0, 100.0)；gamma=('scale', 0.001, 0.01, 0.1, 1.0)；核=RBF
- 在线模型参数：C=0.1；gamma=scale；5 折 CV 后使用全部数据重训；窗口=3.5s
- 特征：FBCCA fused；环境：Python 3.8.20，NumPy 1.24.3，scikit-learn 1.3.2
- SVM 为嵌套分层交叉验证准确率；FBCCA MAX 在同一外层测试折上的固定判别准确率。

| 时间窗(s) | 方法 | 准确率 | ITR (bit/min) |
|---:|---|---:|---:|
| 1.0 | FBCCA MAX | 0.5372 | 16.23 |
| 1.0 | RBF-SVM nested CV | 0.5124 | 13.66 |
| 2.0 | FBCCA MAX | 0.7107 | 20.21 |
| 2.0 | RBF-SVM nested CV | 0.7190 | 20.94 |
| 3.0 | FBCCA MAX | 0.7686 | 17.06 |
| 3.0 | RBF-SVM nested CV | 0.8264 | 21.18 |
| 3.5 | FBCCA MAX | 0.8182 | 17.62 |
| 3.5 | RBF-SVM nested CV | 0.8678 | 21.03 |
