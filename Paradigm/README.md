# YuEEG · Paradigm

YuEEG SSVEP 实验上位机：提供刺激呈现、EEG 串口采集和 FBCCA/SVM 识别功能。实际采集需要兼容的 EEG 硬件、正确的串口端口和相应驱动。

## 环境要求

- Windows 10/11
- Python 3.8（依赖版本按 Python 3.8 配置）
- Git
- EEG 采集设备及其串口驱动（仅运行离线分析/合成信号检查时不需要设备）

本机 VS Code 工作区已配置优先使用 `D:\conda\envs\YuEEG\python.exe`。该路径是本机设置，其他电脑请按下方步骤创建自己的环境。

## 安装

克隆仓库并进入项目目录：

```powershell
git clone <仓库地址>
cd Paradigm
```

创建独立虚拟环境并安装依赖：

```powershell
py -3.8 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果 PowerShell 阻止激活脚本，也可以不激活环境，直接运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

## 启动

激活环境后运行：

```powershell
python run.py
```

程序启动后，在界面中选择 EEG 设备对应的串口。默认串口和采集参数位于 `config.py`，请按实际硬件配置调整。不要在未确认设备固件协议前修改帧格式参数。

## EEG 硬件诊断工具

统一从 `tools/eeg_diagnostics.py` 启动。请在项目根目录运行，或先切换到项目根目录：

```powershell
python tools/eeg_diagnostics.py --help
```

| 命令 | 作用 | 示例 |
|---|---|---|
| `raw` | 打印串口收到的原始通道值，检查串口、帧同步和通道数据；默认持续运行，按 Ctrl+C 结束。 | `python tools/eeg_diagnostics.py raw --port COM7` |
| `continuous` | 连续采集指定时长，报告帧统计、采样率、通道波动、频段能量和信号质量提示。 | `python tools/eeg_diagnostics.py continuous --port COM7 --seconds 5` |
| `selftest` | 切换 ADS1299 内部自检模式，检查各通道幅度和频率是否符合配置。 | `python tools/eeg_diagnostics.py selftest --port COM7 --seconds 3` |
| `waveform` | 打开实时多通道波形和信号质量窗口；窗口内按 `A` 正常采集、`B` 自检、`C` 阻抗测量。也可在界面点击对应按钮。 | `python tools/eeg_diagnostics.py waveform --port COM7` |
| `impedance` | 以阻抗诊断用途启动同一实时窗口；启动后按 `C` 或点击“阻抗测量”按钮。显示各通道阻抗估算，关闭窗口结束。 | `python tools/eeg_diagnostics.py impedance --port COM7` |

`--port` 默认为 `config.py` 中的 `DEFAULT_PORT`。连续采集和自检的默认时长也读取 `config.py`；可用 `--seconds` 覆盖。阻抗估算使用共享配置中的激励参数。请确保串口没有被主程序、串口监视器或其他诊断工具占用。

## 离线对比程序

用于比较算法、刺激范式、刺激尺寸或被试数据的独立脚本放在项目根目录的 `comparisons/` 文件夹中，与硬件诊断及数据处理工具分开。示例：

```powershell
python comparisons/compare_piano_paradigms.py --index 1
python comparisons/compare_piano_fbcca.py
python comparisons/compare_piano_fbcca.py --index 1
python comparisons/compare_piano_size_fbcca.py
python comparisons/compare_fbcca_svm.py <数据集.npz>
python comparisons/compare_subject_data.py
```

## 其他工具

| 程序 | 用途 | 常用启动方式 |
|---|---|---|
| `tools/ssvep_analysis.py` | SSVEP 离线交叉验证、独立留出集评估和钢琴范式分析入口。 | `python tools/ssvep_analysis.py --help` |
| `tools/evaluate_fbcca_svm.py` | 用训练集调参，并在独立留出集评估 FBCCA/SVM。 | `python tools/evaluate_fbcca_svm.py <训练集.npz> <留出集.npz>` |
| `tools/select_subbands.py` | 联合多个数据集搜索 FBCCA 子带并验证泛化。 | `python tools/select_subbands.py --help` |
| `tools/plot_eeg_dataset.py` | 绘制钢琴 SSVEP 数据集的目标频率功率谱。 | `python tools/plot_eeg_dataset.py <数据集.npz>` |
| `tools/plot_eeg_noise.py` | 抽取试次绘制 EEG 波形和频谱，检查噪声。 | `python tools/plot_eeg_noise.py <数据集.npz>` |
| `tools/piano_score_builder.py` | 从简谱文本生成钢琴程序可读取的曲谱 TXT；也可启动 GUI/OCR。 | `python tools/piano_score_builder.py --help` |

所有工具均可加 `--help` 查看参数。`tests/` 中的程序用于本地算法和界面后端检查，不是实验启动入口：

```powershell
python tests/test_fbcca_sanity.py
python tests/test_stimulus_backend.py
python tests/test_svm_sanity.py
```

## 常见问题

- **找不到串口或无法连接：** 确认设备已连接、驱动已安装、串口号正确，并关闭其他占用该串口的软件。
- **缺少 Python 模块：** 确认当前使用的是项目 `.venv` 中的 Python，并重新执行 `python -m pip install -r requirements.txt`。
- **刺激频率或显示时序不符合预期：** 确认 `config.py` 中的显示刷新率与显示器设置相符。

虚拟环境目录、缓存和本地采集数据不应提交到 Git；其他用户克隆仓库后按上述步骤重新创建环境即可。
