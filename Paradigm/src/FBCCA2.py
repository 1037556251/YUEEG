"""FBCCA 信号处理核心：构造参考信号与滤波器组，并执行实时/离线频率识别。"""

from fractions import Fraction

from scipy.signal import butter, lfilter, resample_poly
import os
import sys
sys.path.append("..")  # 添加上级目录到模块搜索路径
import numpy as np

from scipy.linalg import svd
import math
from scipy import signal
from src.paths import resource_path, user_data_dir
from config import (
    FBCCA_NUM_FILTERBANKS, FBCCA_NUM_HARMONICS, FBCCA_SUB_BANDS_HZ,
)

# EEG 按伏特输入。1e-16 V^2 对应 0.01 µV RMS，过滤掉数值常量残差，
# 同时允许真实 EEG 常见的微伏量级信号通过。
EEG_MIN_VARIANCE_V2 = 1e-16


def filterbank(eeg, samp_rate, num_fbs=None, sub_bands_hz=None):
    """把 EEG 拆成多个子带（原 src/filterbank.py，唯一调用者就是本模块）。"""
    bands = tuple(FBCCA_SUB_BANDS_HZ if sub_bands_hz is None else sub_bands_hz)
    if num_fbs is None:
        num_fbs = FBCCA_NUM_FILTERBANKS if sub_bands_hz is None else len(bands)
    if (not isinstance(num_fbs, (int, np.integer)) or
            not 1 <= num_fbs <= len(bands)):
        raise ValueError("滤波器组数量必须在已配置的子带数量范围内")
    bands = bands[:num_fbs]
    y = []
    # 设计陷波滤波器
    f0 = 50
    q = 30
    notch_b, notch_a = signal.iircomb(f0, q, ftype='notch', fs=samp_rate)
    eeg = signal.filtfilt(notch_b, notch_a, eeg)

    nyquist = float(samp_rate) / 2.0
    for low_hz, high_hz in bands:
        low_hz = float(low_hz)
        high_hz = float(high_hz)
        if not (0 < low_hz < high_hz < nyquist):
            raise ValueError("FBCCA 子带必须满足 0 < 低截止 < 高截止 < 奈奎斯特频率")
        stop_low_hz = max(0.1, low_hz - 2.0)
        stop_high_hz = min(nyquist - 0.1, high_hz + 10.0)
        if not stop_low_hz < low_hz < high_hz < stop_high_hz:
            raise ValueError("FBCCA 子带无法建立有效的 Chebyshev 过渡带")
        [N, Wn] = signal.cheb1ord(
            [low_hz, high_hz], [stop_low_hz, stop_high_hz], 3, 40,
            fs=samp_rate,
        )
        [B, A] = signal.cheby1(N, 0.5, Wn, 'bandpass', fs=samp_rate)
        y.append(signal.filtfilt(B, A, eeg))

    y = np.array(y)
    return y


def check_files_format(path):
    filename = []
    pathname = []

    if len(path) == 0:
        raise TypeError('please select valid file')

    elif len(path) == 1:
        (temppathname, tempfilename) = os.path.split(path[0])
        if 'edf' in tempfilename:
            filename.append(tempfilename)
            pathname.append(temppathname)
            return filename, pathname
        elif 'bdf' in tempfilename:
            raise TypeError('unsupport only one neuracle-bdf file')
        else:
            raise TypeError('not support such file format')

    else:
        temp = []
        temppathname = r''
        evtfile = []
        idx = np.zeros((len(path) - 1,))
        for i, ele in enumerate(path):
            (temppathname, tempfilename) = os.path.split(ele)
            if 'data' in tempfilename:
                temp.append(tempfilename)
                if len(tempfilename.split('.')) > 2:
                    try:
                        idx[i] = (int(tempfilename.split('.')[1]))
                    except:
                        raise TypeError('no such kind file')
                else:
                    idx[i] = 0
            elif 'evt' in tempfilename:
                evtfile.append(tempfilename)

        pathname.append(temppathname)
        datafile = [temp[i] for i in np.argsort(idx)]

        if len(evtfile) == 0:
            raise TypeError('not found evt.bdf file')

        if len(datafile) == 0:
            raise TypeError('not found data.bdf file')
        elif len(datafile) > 1:
            print('current readbdfdata() only support continue one data.bdf ')
            return filename, pathname
        else:
            filename.append(datafile[0])
            filename.append(evtfile[0])
            return filename, pathname


def cca_reference(list_freqs, fs, num_smpls, num_harms=3):
    num_freqs = len(list_freqs)
    tidx = np.arange(0, num_smpls) / fs  # time index

    y_ref = np.zeros((num_freqs, 2 * num_harms, num_smpls))
    for freq_i in range(num_freqs):
        tmp = []
        for harm_i in range(1, num_harms + 1):
            stim_freq = list_freqs[freq_i]  # in HZ
            # Sin and Cos
            tmp.extend([np.sin(2 * np.pi * tidx * harm_i * stim_freq),
                        np.cos(2 * np.pi * tidx * harm_i * stim_freq)])
        y_ref[freq_i] = tmp  # 2*num_harms because include both sin and cos

    return y_ref


'''
Base on fbcca, but adapt to our input format
'''


def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def lowpass_filter(data, cutoff, fs, order=5):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("EEG 数据必须是二维数组，形状为 (通道数, 时间点数)")
    if not np.isfinite(data).all():
        raise ValueError("EEG 数据包含 NaN 或 Inf")
    if not np.isfinite(fs) or fs <= 0 or not 0 < cutoff < fs / 2:
        raise ValueError("滤波采样率或截止频率无效")
    b, a = butter_lowpass(cutoff, fs, order=order)
    # 输入形状为 (通道数, 时间点数)，沿时间轴滤波。
    return lfilter(b, a, data, axis=1)


def downsample(data, original_fs, target_fs):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("EEG 数据必须是二维数组，形状为 (通道数, 时间点数)")
    if not np.isfinite(data).all():
        raise ValueError("EEG 数据包含 NaN 或 Inf")
    if not np.isfinite(original_fs) or not np.isfinite(target_fs) or original_fs <= 0 or target_fs <= 0:
        raise ValueError("原始采样率和目标采样率必须为正数")
    if target_fs > original_fs:
        raise ValueError("目标采样率不能高于原始采样率")

    ratio = Fraction(float(target_fs) / float(original_fs)).limit_denominator(10000)
    return resample_poly(data, ratio.numerator, ratio.denominator, axis=1)


def fbcca_realtime(data, list_freqs, org_fs, num_harms=None, num_fbs=None,
                   sub_bands_hz=None):
    target_fs =500 # 算法参考采样率
    data = np.asarray(data, dtype=np.float64)
    frequencies = np.asarray(list_freqs, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("EEG 数据必须为非空二维数组，形状为 (通道数, 时间点数)")
    if not np.isfinite(data).all():
        raise ValueError("EEG 数据包含 NaN 或 Inf")
    if np.any(np.var(data - np.mean(data, axis=1, keepdims=True), axis=1) < EEG_MIN_VARIANCE_V2):
        raise ValueError("EEG 信号包含方差低于 1e-16 V^2 的常量或退化通道")
    if data.shape[1] < 128:
        raise ValueError("EEG 数据过短，至少需要 128 个采样点")
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.isfinite(frequencies).all():
        raise ValueError("候选刺激频率必须是非空有限数值序列")
    if np.any(frequencies <= 0):
        raise ValueError("候选刺激频率必须大于 0")
    if num_harms is None:
        num_harms = FBCCA_NUM_HARMONICS
    if not isinstance(num_harms, (int, np.integer)) or num_harms < 1:
        raise ValueError("谐波数量必须是正整数")
    bands = tuple(FBCCA_SUB_BANDS_HZ if sub_bands_hz is None else sub_bands_hz)
    if num_fbs is None:
        num_fbs = FBCCA_NUM_FILTERBANKS if sub_bands_hz is None else len(bands)
    if (not isinstance(num_fbs, (int, np.integer)) or
            not 1 <= num_fbs <= len(bands)):
        raise ValueError("滤波器组数量必须在已配置的子带数量范围内")
    if not np.isfinite(org_fs) or org_fs <= 0:
        raise ValueError("原始采样率必须是正数")
    if np.max(frequencies) * num_harms >= target_fs / 2:
        raise ValueError("最高谐波超出目标采样率的奈奎斯特频率")

    if org_fs != target_fs:
        data = downsample(data, original_fs=org_fs, target_fs=target_fs)
    if data.shape[1] < 128:
        raise ValueError("重采样后的 EEG 数据过短，至少需要 128 个采样点")

    fb_coefs = np.asarray([math.pow(i, -1.25) + 0.25 for i in range(1, num_fbs + 1)])
    y_ref = cca_reference(frequencies, target_fs, data.shape[1], num_harms)
    r = np.full((num_fbs, len(frequencies)), np.nan, dtype=np.float64)

    fbdata = filterbank(data, target_fs, num_fbs, bands)

    for fb_i in range(num_fbs):
        testdata = fbdata[fb_i]
        _, p = my_cca(testdata, y_ref)
        # my_cca 保证每个参考频率都有一项分数，失败项保持 NaN，不错位。
        r[fb_i] = p

    valid = np.isfinite(r)
    # FBCCA 标准融合：对子带 canonical correlation 做加权平方和。
    weighted_scores = np.where(valid, r ** 2, 0.0) * fb_coefs[:, None]
    rho = np.sum(weighted_scores, axis=0)
    rho[np.sum(valid, axis=0) == 0] = np.nan
    valid_indices = np.flatnonzero(np.isfinite(rho))
    if valid_indices.size == 0:
        raise ValueError("所有候选频率的 CCA 计算均失败")

    result = int(valid_indices[np.argmax(rho[valid_indices])])
    # 返回 FBCCA 加权分数（sum(w*rho^2)），不是单个相关系数。
    return result, float(rho[result])


def fbcca_realtime_features(data, list_freqs, org_fs, num_harms=None, num_fbs=None,
                            sub_bands_hz=None):
    """返回 FBCCA 预测索引、融合分数向量和各子带分数矩阵。"""
    target_fs = 500
    data = np.asarray(data, dtype=np.float64)
    frequencies = np.asarray(list_freqs, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("EEG 数据必须为非空二维数组，形状为 (通道数, 时间点数)")
    if not np.isfinite(data).all():
        raise ValueError("EEG 数据包含 NaN 或 Inf")
    if np.any(np.var(data - np.mean(data, axis=1, keepdims=True), axis=1) < EEG_MIN_VARIANCE_V2):
        raise ValueError("EEG 信号包含方差低于 1e-16 V^2 的常量或退化通道")
    if data.shape[1] < 128:
        raise ValueError("EEG 数据过短，至少需要 128 个采样点")
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.isfinite(frequencies).all():
        raise ValueError("候选刺激频率必须是非空有限数值序列")
    if np.any(frequencies <= 0):
        raise ValueError("候选刺激频率必须大于 0")
    if num_harms is None:
        num_harms = FBCCA_NUM_HARMONICS
    if not isinstance(num_harms, (int, np.integer)) or num_harms < 1:
        raise ValueError("谐波数量必须是正整数")
    bands = tuple(FBCCA_SUB_BANDS_HZ if sub_bands_hz is None else sub_bands_hz)
    if num_fbs is None:
        num_fbs = FBCCA_NUM_FILTERBANKS if sub_bands_hz is None else len(bands)
    if (not isinstance(num_fbs, (int, np.integer)) or
            not 1 <= num_fbs <= len(bands)):
        raise ValueError("滤波器组数量必须在已配置的子带数量范围内")
    if not np.isfinite(org_fs) or org_fs <= 0:
        raise ValueError("原始采样率必须是正数")
    if np.max(frequencies) * num_harms >= target_fs / 2:
        raise ValueError("最高谐波超出目标采样率的奈奎斯特频率")
    if org_fs != target_fs:
        data = downsample(data, original_fs=org_fs, target_fs=target_fs)
    if data.shape[1] < 128:
        raise ValueError("重采样后的 EEG 数据过短，至少需要 128 个采样点")

    weights = np.asarray([math.pow(i, -1.25) + 0.25 for i in range(1, num_fbs + 1)])
    references = cca_reference(frequencies, target_fs, data.shape[1], num_harms)
    subband_scores = np.full((num_fbs, len(frequencies)), np.nan, dtype=np.float64)
    filtered = filterbank(data, target_fs, num_fbs, bands)
    for band_index in range(num_fbs):
        _, scores = my_cca(filtered[band_index], references)
        subband_scores[band_index] = scores
    valid = np.isfinite(subband_scores)
    fused_scores = np.sum(np.where(valid, subband_scores ** 2, 0.0) * weights[:, None], axis=0)
    fused_scores[np.sum(valid, axis=0) == 0] = np.nan
    valid_indices = np.flatnonzero(np.isfinite(fused_scores))
    if valid_indices.size == 0:
        raise ValueError("所有候选频率的 CCA 计算均失败")
    result = int(valid_indices[np.argmax(fused_scores[valid_indices])])
    return result, fused_scores, subband_scores


def jfpm_scores(data, list_freqs, org_fs, phases_rad,
                num_harms=None, num_fbs=None, sub_bands_hz=None,
                latency_seconds=0.0):
    """相位敏感 CCA：每个目标用固定初相的谐波参考；
    latency_seconds 用于把参考相位按 2πfτ 前移，补偿刺激到响应的视觉延迟。
    """
    data = np.asarray(data, dtype=np.float64)
    frequencies = np.asarray(list_freqs, dtype=np.float64)
    phases = np.asarray(phases_rad, dtype=np.float64)
    target_fs = 500
    num_harms = FBCCA_NUM_HARMONICS if num_harms is None else num_harms
    bands = tuple(FBCCA_SUB_BANDS_HZ if sub_bands_hz is None else sub_bands_hz)
    num_fbs = (FBCCA_NUM_FILTERBANKS if (num_fbs is None and sub_bands_hz is None)
               else (len(bands) if num_fbs is None else num_fbs))
    if (not isinstance(num_fbs, (int, np.integer)) or
            not 1 <= num_fbs <= len(bands)):
        raise ValueError("滤波器组数量必须在已配置的子带数量范围内")
    if (frequencies.ndim != 1 or phases.shape != frequencies.shape or
            frequencies.size == 0 or not np.isfinite(frequencies).all() or
            not np.isfinite(phases).all()):
        raise ValueError("JFPM 频率与初相配置必须等长且为有限数值")
    if (not isinstance(num_harms, (int, np.integer)) or num_harms < 1 or
            np.any(frequencies <= 0) or
            np.max(frequencies) * num_harms >= target_fs / 2):
        raise ValueError("JFPM 频率或谐波超出奈奎斯特范围")
    if (data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 128 or
            not np.isfinite(data).all()):
        raise ValueError("JFPM 输入必须是至少 128 点的有限二维 EEG 数据")
    if np.any(np.var(data - np.mean(data, axis=1, keepdims=True), axis=1) < EEG_MIN_VARIANCE_V2):
        raise ValueError("EEG 信号包含方差低于 1e-16 V^2 的常量或退化通道")
    if org_fs != target_fs:
        data = downsample(data, original_fs=org_fs, target_fs=target_fs)
    if data.shape[1] < 128:
        raise ValueError("重采样后的 EEG 数据过短，至少需要 128 个采样点")

    time_axis = np.arange(data.shape[1], dtype=np.float64) / target_fs
    references = np.empty((frequencies.size, 1, data.shape[1]), dtype=np.float64)
    latency = float(latency_seconds or 0.0)
    for index, (frequency, phase) in enumerate(zip(frequencies, phases)):
        effective = phase + 2.0 * np.pi * frequency * latency
        references[index, 0] = sum(
            np.sin(2 * np.pi * harmonic * frequency * time_axis + harmonic * effective)
            / harmonic
            for harmonic in range(1, num_harms + 1)
        )

    filtered = filterbank(data, target_fs, num_fbs)
    weights = np.asarray([
        math.pow(index, -1.25) + 0.25 for index in range(1, num_fbs + 1)
    ])
    scores = np.zeros(frequencies.size, dtype=np.float64)
    for band_index, band_data in enumerate(filtered):
        # 规范相关：用空间滤波器把多通道合成一路再和参考相关。
        # 旧实现取"单通道相关最大"，丢掉了空间滤波，判别力明显偏低。
        _, correlations = my_cca(band_data, references)
        band_scores = np.asarray(correlations, dtype=np.float64).ravel()
        band_scores = band_scores[:frequencies.size]
        if band_scores.size != frequencies.size:
            raise ValueError("JFPM 相关得分维度与目标数不一致")
        scores += weights[band_index] * band_scores
    if not np.isfinite(scores).all():
        raise ValueError("JFPM 相位相关计算失败")
    result = int(np.argmax(scores))
    return result, scores


def jfpm_realtime(data, list_freqs, org_fs, phases_rad,
                  num_harms=None, num_fbs=None, sub_bands_hz=None,
                  latency_seconds=0.0):
    """相位敏感 CCA 的实时入口，只返回命中索引与得分。"""
    index, scores = jfpm_scores(
        data, list_freqs, org_fs, phases_rad, num_harms=num_harms,
        num_fbs=num_fbs, sub_bands_hz=sub_bands_hz,
        latency_seconds=latency_seconds)
    return index, float(scores[index])


def my_cca(input_x, input_y):
    input_x = np.asarray(input_x, dtype=np.float64)
    input_y = np.asarray(input_y, dtype=np.float64)
    if input_x.ndim != 2 or input_y.ndim != 3:
        raise ValueError("CCA 输入形状必须分别为 (通道, 时间) 和 (频率, 参考维度, 时间)")
    if input_x.shape[1] != input_y.shape[2] or input_x.shape[1] == 0:
        raise ValueError("CCA 信号与参考信号的时间长度不一致或为空")
    if not np.isfinite(input_x).all() or not np.isfinite(input_y).all():
        raise ValueError("CCA 输入包含 NaN 或 Inf")

    p = []
    # 先去均值，再用 SVD 截断数值零空间；不显式求逆协方差矩阵。
    x_centered = input_x.T - np.mean(input_x.T, axis=0, keepdims=True)
    # Constant/near-constant EEG has no usable temporal variance. Filtering can
    # leave tiny numerical residuals, so reject degenerate input before CCA.
    if np.any(np.var(x_centered, axis=0) < EEG_MIN_VARIANCE_V2):
        raise ValueError("EEG 信号包含方差低于 1e-16 V^2 的常量或退化通道")

    def orthonormal_basis(matrix):
        u, singular_values, _ = svd(matrix, full_matrices=False)
        if singular_values.size == 0 or singular_values[0] == 0:
            return u[:, :0]
        tolerance = (np.finfo(np.float64).eps * max(matrix.shape)
                     * singular_values[0])
        return u[:, singular_values > tolerance]

    Q_x = orthonormal_basis(x_centered)
    for i_target in input_y:
        i_target = i_target.T
        try:
            i_target = i_target - np.mean(i_target, axis=0, keepdims=True)
            Q_y = orthonormal_basis(i_target)
            if Q_x.shape[1] == 0 or Q_y.shape[1] == 0:
                p.append(np.nan)
                continue
            data_svd = np.dot(Q_x.T, Q_y)
            U, S, V = svd(data_svd)
        except np.linalg.LinAlgError:
            # 保留频率位置，防止后续与候选频率数组错位。
            p.append(np.nan)
            continue
        p.append(float(S[0]) if S.size and np.isfinite(S[0]) else np.nan)

    valid_indices = [index for index, score in enumerate(p) if np.isfinite(score)]
    result = max(valid_indices, key=lambda index: p[index]) + 1 if valid_indices else None

    return result, p

if __name__ == "__main__":

    # 加载npz文件
    channel = [1, 2, 3, 4, 5, 6, 7, 8]
    freqlist = [15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 15.2, 14.2, 13.2, 12.2, 11.2, 10.2, 9.2, 8.2, 15.4, 14.4,
                13.4, 12.4, 11.4, 10.4, 9.4, 8.4, 15.6, 14.6, 13.6, 12.6, 11.6, 10.6, 9.6, 8.6, 15.8, 14.8, 13.8, 12.8,
                11.8, 10.8, 9.8, 8.8]
    for item in freqlist:
        filename = f"{item}Hz.npy"
        data_path = user_data_dir() / "data_save" / filename
        if not data_path.is_file():
            data_path = resource_path("data_save", filename)
        eeg_data = np.load(data_path)
        eeg_data = np.array([eeg_data[i - 1] for i in channel])
        result, score = fbcca_realtime(eeg_data, freqlist, 250)
        # print(result, score)
        print(f"频率为：{freqlist[result]}Hz, 实际为:{item}Hz, 得分：{score}")
