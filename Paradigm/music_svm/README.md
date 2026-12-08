# SGBJ MUSIC + SVM 离线评估

运行：

```powershell
python music_svm/run.py --window 2.5
```

脚本读取 `data_save/piano_compare/sgbj/piano_*.npz`，按事件记录截取单试次，默认丢弃视觉延迟 0.14 秒；交叉验证按采集文件留一，防止同一文件的试次同时进入训练和测试。不同文件的目标索引排列会先统一成按频率升序的类别。

## 算法复现与限制

Python `music_spectrum` 已按 MATLAB `pmusic` 的矩阵输入流程实现：对原始 `(通道, 时间)` 数据矩阵做完整右奇异向量分解，取前 `p` 维信号子空间，并按 `pmusic` 的频率响应公式计算伪谱。对同一条 SGBJ 试次，归一化谱与 MATLAB `MUSIC_cc` 最大绝对误差为 `5.6e-16`。

`corrtestcc` 中的参考输入是 3 秒、250 Hz 的单通道正弦信号，MUSIC 阶数为 20。对这种纯音，`pmusic` 的零特征值子空间存在不唯一的数值基；不同 LAPACK/SVD 实现会产生不同参考谱。因此，`reference_spectra.npz` 保存了 MATLAB R2025a 对七个 SGBJ 目标频率生成的归一化参考谱，Python 端按原 `corrtestcc` 做 Pearson 相关。这避免跨实现对零空间基的任意选择造成特征漂移。

SVM 使用 RBF 核并对齐 libsvm `-t 3` 默认参数（C=1、gamma=1/特征数）。验证采用按采集文件留一，避免同一采集中的试次同时训练和测试；这与原 MATLAB 脚本随机逐试次 50/50 划分不同，结果更适合衡量跨采集泛化。MATLAB 环境缺少 Statistics and Machine Learning Toolbox 的 `corr` 和 libsvm，因此无法直接复跑原脚本全部流程，但谱与相关特征步骤可独立核验。

当前 2.5 秒窗口的按文件留一准确率为 39.1%（910 个试次，13 个文件）。这是跨采集离线结果，不能与旧 MATLAB 脚本的随机划分准确率直接比较，也不代表在线性能。
