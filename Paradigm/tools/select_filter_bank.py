# -*- coding: utf-8 -*-
"""FBCCA 滤波与子带联合选择工具：多批次联合搜索 + 泛用性验证。

两级搜索，先用少量算力定滤波，再在滤波之上掏子带：
    阶段 1  滤波网格（带通低截止 × 高截止 × 陷波 Q），子带固定为探针配置。
            每个组合都要从 eeg_raw 重算一遍基带信号，是唯一昂贵的部分。
    阶段 2  取阶段 1 的前若干名滤波，在其上枚举子带（数量、每带低/高截止）。
    阶段 3  联合排序（各 run 均值 + 最差格）、留一 run 交叉验证、bootstrap。

为什么必须从 eeg_raw 重算
    npz 里存的 eeg 已按采集当时的带通与陷波滤过，改参数后无法回收被滤掉的
    频段，所以只重算滤波这一段；切窗、CCA、融合权重全部走 src/FBCCA2 本体，
    与在线路径逐位一致。

数值口径
    陷波 iirnotch(50, Q) + filtfilt，带通 butter(4) + sosfiltfilt；
    FBCCA 融合 w_i = i^-1.25 + 0.25，argmax 取 0 基索引。

运行示例（项目根目录，一条命令一行）
    # 八批数据，扫滤波再扫子带
    python tools/select_filter_bank.py --run c22=data_save/piano_compare/sgbj/piano_circles_22.npz --run c20=data_save/piano_compare/sgbj/piano_circles_20.npz

    # 换网格并复用缓存
    python tools/select_filter_bank.py --run ... --bandpass-lows 2 3 4 --bandpass-highs 26 28 30 --cache results/filter_bank_select_20261208/filter_bank_cache.npz

    # 只挑滤波、不掏子带
    python tools/select_filter_bank.py --run ... --skip-subbands

输出
    <output>/filter_bank_report.md      人看的报告
    <output>/filter_bank_result.json    机器读的结果
    <output>/filter_bank_snippet.py     推荐配置片段，可直接粘进 config.py
    <output>/filter_bank_cache.npz      分带分数缓存（换网格可复用）
"""

import argparse
import itertools
import json
import time
from pathlib import Path
import sys

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src import FBCCA2
from ssvep_analysis import load_run, create_output_directory

DEFAULT_BANDPASS_LOWS = (2.0, 3.0, 4.0)
DEFAULT_BANDPASS_HIGHS = (24.0, 26.0, 28.0, 30.0, 35.0)
DEFAULT_NOTCH_QS = (10.0,)
DEFAULT_KS = (3, 4, 5, 6)
DEFAULT_LO0S = (2.0, 4.0, 6.0, 8.0)
DEFAULT_STEPS = (2.0, 3.0, 4.0, 5.0, 6.0)
DEFAULT_SUBBAND_HIGHS = (24.0, 26.0, 28.0, 30.0)
DEFAULT_CANDIDATE_LOWS = tuple(float(v) for v in range(2, 34, 2)) + (13.0,)


def log(message=""):
    print(message, flush=True)


# ---------------------------------------------------------------- 数据与滤波


def parse_run_specs(specs):
    """把 --run 解析成 [(名字, 路径)]，支持 NAME=PATH 或纯路径。"""
    runs = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = Path(path).stem
        name, path = name.strip(), Path(path.strip())
        if not path.is_file():
            raise ValueError("找不到采集文件：{}".format(path))
        if any(existing == name for existing, _ in runs):
            raise ValueError("run 名字重复：{}".format(name))
        runs.append((name, path))
    if not runs:
        raise ValueError("至少需要一个 --run")
    return runs


def load_run_data(path, windows, latency_seconds):
    """读 eeg_raw 整段与试次区间。

    滤波必须在整段上做再切窗，才与采集时写入 npz 的 eeg 口径一致；
    段内 filtfilt 在 2 Hz 这种低截止下边界效应明显，会改变准确率。
    """
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
    paradigm = metadata.get("paradigm")
    if paradigm not in ("block", "ring", "circles"):
        raise ValueError("{} 的元数据缺少有效范式标记".format(path))
    run = load_run(path, paradigm)
    sample_rate = float(run["sample_rate"])
    frequencies = np.asarray(
        run["metadata"].get("target_frequencies_hz", []), dtype=np.float64
    )
    if frequencies.size == 0:
        raise ValueError("{} 缺少目标频率映射".format(path))
    base = int(run["metadata"]["sample_start_index"])
    latency_samples = int(round(sample_rate * latency_seconds))
    max_samples = int(round(sample_rate * max(windows)))
    raw = np.asarray(run["eeg_raw"], dtype=np.float64)

    spans, labels = [], []
    for epoch in run["epochs"]:
        if epoch["true_index"] is None:
            continue
        start = int(epoch["start_index"]) + latency_samples
        end = int(epoch["end_index"])
        if end - start < max_samples:
            continue
        spans.append((start, end))
        labels.append(int(epoch["true_index"]))
    if not spans:
        raise ValueError("{} 没有可用试次（最长窗 {:.2f}s）".format(path, max(windows)))
    return raw, np.asarray(labels, dtype=np.int64), frequencies, sample_rate, spans, base


def cut_segments(banded, spans, windows, sample_rate, base):
    """把整段滤波结果按试次与窗长切成 (试次, 窗, 通道, 最长窗采样点)。"""
    max_samples = int(round(sample_rate * max(windows)))
    segments = np.full(
        (len(spans), len(windows), banded.shape[0], max_samples), np.nan)
    for index, (start, _) in enumerate(spans):
        offset = start - base
        for window_index, seconds in enumerate(windows):
            number = int(round(sample_rate * seconds))
            chunk = banded[:, offset:offset + number]
            if chunk.shape[1] == number:
                segments[index, window_index, :, :number] = chunk
    return segments


def prefilter(segments, sample_rate, low, high, quality):
    """陷波 + 带通，逐通道沿时间轴，与在线滤波链一致。"""
    if not 0 < low < high < sample_rate / 2:
        raise ValueError("带通需满足 0 < 低 < 高 < 奈奎斯特")
    notch_b, notch_a = signal.iirnotch(
        config.SSVEP_NOTCH_FREQ_HZ, quality, fs=sample_rate)
    bandpass = signal.butter(
        4, (low, high), btype="bandpass", fs=sample_rate, output="sos")
    flat = segments.reshape(-1, segments.shape[-1])
    filtered = np.full_like(flat, np.nan)
    for index in range(flat.shape[0]):
        row = flat[index]
        if not np.isfinite(row).all():
            continue
        filtered[index] = signal.sosfiltfilt(bandpass, signal.filtfilt(notch_b, notch_a, row))
    return filtered.reshape(segments.shape)


# ------------------------------------------------------------------ FBCCA


def band_scores(segments, frequencies, sample_rate, bands, windows, harms):
    """为每个 (试次, 窗, 带) 算各频相关系数，返回 (试次, 窗, 带, 频率)。"""
    scores = np.full(
        (segments.shape[0], len(windows), len(bands), len(frequencies)), np.nan)
    references = {}
    for window_index, seconds in enumerate(windows):
        number = int(round(sample_rate * seconds))
        references[window_index] = FBCCA2.cca_reference(
            list(frequencies), sample_rate, number, harms)
    for band_index, band in enumerate(bands):
        for window_index in range(len(windows)):
            number = int(round(sample_rate * windows[window_index]))
            reference = references[window_index]
            for trial_index in range(segments.shape[0]):
                chunk = segments[trial_index, window_index, :, :number]
                if not np.isfinite(chunk).all():
                    continue
                filtered = FBCCA2.filterbank(chunk, sample_rate, 1, [band])[0]
                _, values = FBCCA2.my_cca(filtered, reference)
                scores[trial_index, window_index, band_index, :] = values
    return scores


def fuse_predictions(scores, config_tuple, band_index, window_index):
    """按 FBCCA 权重融合指定子带配置，返回 (预测索引, 是否有效) 两列。"""
    indices = [band_index[band] for band in config_tuple]
    coefficients = np.asarray(
        [(i + 1) ** -1.25 + 0.25 for i in range(len(indices))], dtype=np.float64)
    sub = scores[:, window_index, indices, :] ** 2
    valid = np.isfinite(sub)
    usable = valid.any(axis=1).any(axis=1)
    fused = np.nansum(np.where(valid, sub, 0.0) * coefficients[None, :, None], axis=1)
    predicted = np.argmax(fused, axis=1)
    predicted[~usable] = -1
    return predicted


def accuracy(scores, labels, config_tuple, band_index, window_index):
    predicted = fuse_predictions(scores, config_tuple, band_index, window_index)
    return float((predicted == labels).mean())


# --------------------------------------------------------------- 网格构造


def parse_probe(spec):
    """解析 --probe-subbands：auto 取当前 config，或 "7:30,10:30" 形式。"""
    if not spec or spec.lower() == "auto":
        return tuple((float(low), float(high)) for low, high in config.FBCCA_SUB_BANDS_HZ)
    bands = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        low, high = item.split(":")
        bands.append((float(low), float(high)))
    if not bands:
        raise ValueError("--probe-subbands 解析为空")
    return tuple(bands)


def band_pool(lows, highs):
    """候选子带并集，剔除 low + 2 > high 的无效组合。"""
    bands = [(float(low), float(high)) for low in lows for high in highs
             if low + 2.0 <= high]
    if not bands:
        raise ValueError("候选子带为空，请检查 --candidate-lows/--subband-highs")
    return bands


def parse_subband_configs(spec):
    """解析 --subband-configs：'4:28,8:28|5:28,9:28,13:28' 这种直接给定的配置列表。"""
    configs = []
    for block in spec.split("|"):
        block = block.strip()
        if not block:
            continue
        bands = []
        for item in block.split(","):
            item = item.strip()
            if not item:
                continue
            low, high = item.split(":")
            bands.append((float(low), float(high)))
        if bands:
            configs.append(tuple(bands))
    if not configs:
        raise ValueError("--subband-configs 解析为空")
    return configs


def subband_grid(ks, lo0s, steps, highs, pool):
    """按等差数列枚举子带配置；只接受完全落在候选带并集里的配置。"""
    pool_set = set(pool)
    grid = []
    for k in ks:
        for lo0 in lo0s:
            for step in steps:
                lows = tuple(lo0 + index * step for index in range(k))
                for high in highs:
                    if lows[-1] + 2.0 > high:
                        continue
                    config_tuple = tuple((low, high) for low in lows)
                    if all(band in pool_set for band in config_tuple) and \
                            config_tuple not in grid:
                        grid.append(config_tuple)
    if not grid:
        raise ValueError("子带网格为空，请放宽 --ks/--lo0s/--steps/--subband-highs")
    return grid


# ------------------------------------------------------------------ 缓存


class ScoreCache:
    """分带分数缓存：键由 run、滤波参数、子带集合标签组成。"""

    def __init__(self, path, rebuild=False):
        self.path = Path(path) if path else None
        self.entries = {}
        self.bands = {}
        self.windows = None
        if self.path and self.path.is_file() and not rebuild:
            try:
                with np.load(self.path, allow_pickle=False) as archive:
                    self.windows = [float(v) for v in archive["windows"]]
                    for key in archive.files:
                        if key.startswith("bandset__") or key == "windows":
                            continue
                        tag = key.split("__")[2]
                        self.bands.setdefault(tag, [
                            (float(a), float(b)) for a, b in archive["bandset__" + tag]])
                        self.entries[key] = np.asarray(archive[key], dtype=np.float32)
                log("复用缓存 {}（{} 条）".format(self.path, len(self.entries)))
            except Exception as error:
                log("缓存不可用（{}），改为重算".format(error))
                self.entries, self.bands, self.windows = {}, {}, None

    def compatible(self, windows):
        if self.windows is None:
            return True
        return len(self.windows) == len(windows) and np.allclose(self.windows, windows)

    def get(self, name, low, high, quality, tag, windows, bands=None):
        if not self.compatible(windows):
            return None
        key = self.key(name, low, high, quality, tag)
        entry = self.entries.get(key)
        if entry is None:
            return None
        if bands is not None:
            stored = self.bands.get(tag)
            if stored is None or [tuple(band) for band in stored] != [tuple(band) for band in bands]:
                return None
        return entry

    def put(self, name, low, high, quality, tag, bands, scores, windows):
        key = self.key(name, low, high, quality, tag)
        self.entries[key] = scores.astype(np.float32)
        self.bands[tag] = [tuple(band) for band in bands]
        self.windows = list(windows)

    @staticmethod
    def key(name, low, high, quality, tag):
        return "{}__{:g}_{:g}_{:g}__{}".format(name, low, high, quality, tag)

    def save(self):
        if not self.path or not self.entries:
            return
        payload = {"bandset__" + tag: np.asarray(bands, dtype=np.float64)
                   for tag, bands in self.bands.items()}
        payload.update(self.entries)
        payload["windows"] = np.asarray(self.windows or [], dtype=np.float64)
        np.savez_compressed(self.path, **payload)


# ------------------------------------------------------------------ 主流程


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="FBCCA 滤波与子带联合选择：多批次联合搜索 + 泛用性验证")
    parser.add_argument("--run", action="append", required=True, metavar="NAME=PATH",
                        help="采集文件，可重复；NAME 建议写成 <数据集>-<范式>")
    parser.add_argument("--windows", type=float, nargs="+", default=[2.5, 3.0],
                        help="评估窗长（秒）")
    parser.add_argument("--primary-window", type=float, default=None,
                        help="排序主口径窗长，默认取 --windows 最大值")
    parser.add_argument("--latency", type=float,
                        default=float(config.PIANO_COMPARE_LATENCY_SECONDS),
                        help="窗口起点相对刺激开始的延迟（秒）")
    parser.add_argument("--harms", type=int,
                        default=int(config.PIANO_SSVEP_NUM_HARMONICS),
                        help="FBCCA 谐波数")
    parser.add_argument("--bandpass-lows", type=float, nargs="+",
                        default=list(DEFAULT_BANDPASS_LOWS))
    parser.add_argument("--bandpass-highs", type=float, nargs="+",
                        default=list(DEFAULT_BANDPASS_HIGHS))
    parser.add_argument("--notch-qs", type=float, nargs="+", default=list(DEFAULT_NOTCH_QS))
    parser.add_argument("--probe-subbands", default="auto",
                        help="阶段 1 的探针子带，auto=当前 config；或 '7:30,10:30'")
    parser.add_argument("--skip-subbands", action="store_true",
                        help="只做阶段 1（滤波）")
    parser.add_argument("--top-filters", type=int, default=3,
                        help="阶段 2 用阶段 1 前几名的滤波")
    parser.add_argument("--candidate-lows", type=float, nargs="+",
                        default=list(DEFAULT_CANDIDATE_LOWS))
    parser.add_argument("--subband-highs", type=float, nargs="+",
                        default=list(DEFAULT_SUBBAND_HIGHS))
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--lo0s", type=float, nargs="+", default=list(DEFAULT_LO0S))
    parser.add_argument("--steps", type=float, nargs="+", default=list(DEFAULT_STEPS))
    parser.add_argument("--subband-configs", default="",
                        help="直接指定子带配置，用 | 分隔配置、逗号分隔子带、冒号连接低高截止，"
                             "例如 '4:28,8:28,12:28,16:28|5:28,9:28,13:28,17:28'；"
                             "给了就跳过 --ks/--lo0s/--steps 的等步长枚举")
    parser.add_argument("--gate", type=float, default=0.55,
                        help="硬门槛：任一 run 的主口径准确率不得低于该值")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--cache", default="",
                        help="缓存路径；空字符串表示放在输出目录")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output", default="filter_bank_select")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    windows = sorted(float(value) for value in args.windows)
    primary_window = float(args.primary_window or windows[-1])
    if primary_window not in windows:
        raise ValueError("--primary-window 必须在 --windows 里")
    primary_index = windows.index(primary_window)
    rng = np.random.default_rng(args.seed)

    run_specs = parse_run_specs(args.run)
    runs = {}
    log("载入 {} 个 run".format(len(run_specs)))
    for name, path in run_specs:
        raw, labels, frequencies, sample_rate, spans, base = load_run_data(
            path, windows, args.latency)
        runs[name] = {"raw": raw, "labels": labels, "frequencies": frequencies,
                      "sample_rate": sample_rate, "spans": spans, "base": base}
        log("  {}：{} 试次，{} 通道，{:.0f} Hz，频率 {}".format(
            name, len(labels), raw.shape[0], sample_rate,
            "/".join("{:.2f}".format(value) for value in frequencies)))

    probe = parse_probe(args.probe_subbands)
    ceiling = min(data["sample_rate"] for data in runs.values()) / 2
    filter_grid = [(float(low), float(high), float(quality))
                   for low, high, quality in itertools.product(
                       args.bandpass_lows, args.bandpass_highs, args.notch_qs)
                   if 0 < low < high < ceiling]
    if not filter_grid:
        raise ValueError("滤波网格为空，请检查 --bandpass-lows/--bandpass-highs/--notch-qs")

    output_dir = create_output_directory(args.results_dir, args.output)
    cache_path = Path(args.cache) if args.cache else output_dir / "filter_bank_cache.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = ScoreCache(cache_path, args.rebuild_cache)

    log("滤波网格 {} 组；探针子带 {}".format(
        len(filter_grid), " ".join("{:g}-{:g}".format(a, b) for a, b in probe)))
    log("输出目录 {}".format(output_dir))

    # ---- 阶段 1：滤波
    log("")
    log("阶段 1：滤波网格")
    filter_rows = []
    filter_scores = {}
    started = time.time()
    for low, high, quality in filter_grid:
        per_run = {}
        for name, data in runs.items():
            scores = cache.get(name, low, high, quality, "probe", windows)
            if scores is None:
                banded = prefilter(data["raw"], data["sample_rate"], low, high, quality)
                segments = cut_segments(banded, data["spans"], windows,
                                        data["sample_rate"], data["base"])
                scores = band_scores(segments, data["frequencies"], data["sample_rate"],
                                     list(probe), windows, args.harms)
                cache.put(name, low, high, quality, "probe", probe, scores, windows)
            filter_scores[(low, high, quality, name)] = scores
            band_index = {band: index for index, band in enumerate(probe)}
            per_run[name] = [
                accuracy(scores, data["labels"], probe, band_index, window_index)
                for window_index in range(len(windows))]
        values = [per_run[name][primary_index] for name in runs]
        row = {"low": low, "high": high, "quality": quality,
               "mean": float(np.mean(values)), "worst": float(np.min(values)),
               "values": {name: float(per_run[name][primary_index]) for name in runs},
               "per_run": per_run}
        filter_rows.append(row)
        log("  ({:g},{:g}) Q={:g} → 均值 {:.4f} 最差 {:.4f}".format(
            low, high, quality, row["mean"], row["worst"]))
    log("阶段 1 用时 {:.0f}s".format(time.time() - started))
    filter_rows.sort(key=lambda row: (-row["mean"], -row["worst"]))

    # ---- 阶段 2：子带
    subband_rows = []
    if not args.skip_subbands:
        log("")
        log("阶段 2：子带网格（阶段 1 前 {} 名滤波）".format(args.top_filters))
        if args.subband_configs:
            grid = parse_subband_configs(args.subband_configs)
            pool = sorted({band for config_tuple in grid for band in config_tuple})
            log("自定义子带配置 {} 个，候选带 {} 个".format(len(grid), len(pool)))
        else:
            pool = band_pool(args.candidate_lows, args.subband_highs)
            grid = subband_grid(args.ks, args.lo0s, args.steps, args.subband_highs, pool)
            log("候选带 {} 个，配置 {} 个".format(len(pool), len(grid)))
        started = time.time()
        for row in filter_rows[:args.top_filters]:
            low, high, quality = row["low"], row["high"], row["quality"]
            scores_by_run, band_index = {}, {}
            for name, data in runs.items():
                scores = cache.get(name, low, high, quality, "pool", windows, pool)
                if scores is None:
                    banded = prefilter(data["raw"], data["sample_rate"],
                                       low, high, quality)
                    segments = cut_segments(banded, data["spans"], windows,
                                            data["sample_rate"], data["base"])
                    scores = band_scores(segments, data["frequencies"],
                                         data["sample_rate"], list(pool), windows,
                                         args.harms)
                    cache.put(name, low, high, quality, "pool", pool, scores, windows)
                scores_by_run[name] = scores
                band_index[name] = {band: index for index, band in enumerate(pool)}
            for config_tuple in grid:
                per_run = {}
                for name, data in runs.items():
                    per_run[name] = [
                        accuracy(scores_by_run[name], data["labels"], config_tuple,
                                 band_index[name], window_index)
                        for window_index in range(len(windows))]
                values = [per_run[name][primary_index] for name in runs]
                subband_rows.append({
                    "filter": [low, high, quality],
                    "config": [list(band) for band in config_tuple],
                    "mean": float(np.mean(values)), "worst": float(np.min(values)),
                    "values": {name: float(per_run[name][primary_index]) for name in runs}})
            log("  滤波 ({:g},{:g}) Q={:g} 完成 {:.0f}s".format(
                low, high, quality, time.time() - started))
        log("阶段 2 用时 {:.0f}s".format(time.time() - started))
    subband_rows.sort(key=lambda row: (-row["mean"], -row["worst"]))

    # ---- 阶段 3：泛用性
    log("")
    log("阶段 3：泛用性")
    candidates = []
    for row in filter_rows:
        if row["worst"] < args.gate:
            continue
        candidates.append({"filter": [row["low"], row["high"], row["quality"]],
                           "config": None, "mean": row["mean"], "worst": row["worst"],
                           "values": row["values"]})
    for row in subband_rows:
        if row["worst"] < args.gate:
            continue
        candidates.append({"filter": row["filter"], "config": row["config"],
                           "mean": row["mean"], "worst": row["worst"],
                           "values": row["values"]})
    candidates.sort(key=lambda row: (-row["mean"], -row["worst"]))
    if not candidates:
        log("没有候选通过门槛 {:.2f}，改按均值取前 {} 个".format(args.gate, args.top))
        candidates = [{"filter": [row["low"], row["high"], row["quality"]],
                       "config": None, "mean": row["mean"], "worst": row["worst"],
                       "values": row["values"]} for row in filter_rows[:args.top]]

    def describe(candidate):
        if candidate["config"] is None:
            return "滤波 ({:g},{:g}) Q={:g}".format(*candidate["filter"])
        return "滤波 ({:g},{:g}) Q={:g} + 子带 {}".format(
            candidate["filter"][0], candidate["filter"][1], candidate["filter"][2],
            " ".join("{:g}-{:g}".format(a, b) for a, b in candidate["config"]))

    loro_rows = []
    for name in runs:
        others = [key for key in runs if key != name]
        if not others:
            continue
        best = max(candidates, key=lambda row: (
            np.mean([row["values"][key] for key in others]),
            np.min([row["values"][key] for key in others])))
        loro_rows.append({"held_out": name, "chosen": describe(best),
                          "train_mean": float(np.mean([best["values"][key] for key in others])),
                          "held_out_value": float(best["values"][name])})

    groups = {}
    for name in runs:
        if "-" not in name:
            groups = {}
            break
        groups.setdefault(name.split("-", 1)[0], []).append(name)
    lodo_rows = []
    if len(groups) > 1:
        for group, members in groups.items():
            others = [key for key in runs if key not in members]
            if not others:
                continue
            best = max(candidates, key=lambda row: (
                np.mean([row["values"][key] for key in others]),
                np.min([row["values"][key] for key in others])))
            lodo_rows.append({
                "held_out_group": group, "chosen": describe(best),
                "train_mean": float(np.mean([best["values"][key] for key in others])),
                "held_out_mean": float(np.mean([best["values"][key] for key in members]))})

    bootstrap = {}
    if candidates and args.bootstrap > 0:
        best = candidates[0]
        low, high, quality = best["filter"]
        config_tuple = tuple(tuple(band) for band in best["config"]) if best["config"] else probe
        hits, total = [], 0
        for name, data in runs.items():
            banded = prefilter(data["raw"], data["sample_rate"], low, high, quality)
            segments = cut_segments(banded, data["spans"], windows,
                                    data["sample_rate"], data["base"])
            scores = band_scores(segments, data["frequencies"], data["sample_rate"],
                                 list(config_tuple), windows, args.harms)
            band_index = {band: index for index, band in enumerate(config_tuple)}
            predicted = fuse_predictions(scores, config_tuple, band_index, primary_index)
            hits.append((predicted == data["labels"]).astype(np.float64))
            total += len(data["labels"])
        merged = np.concatenate(hits)
        samples = [merged[rng.integers(0, len(merged), len(merged))].mean()
                   for _ in range(args.bootstrap)]
        bootstrap = {"accuracy": float(merged.mean()),
                     "low": float(np.percentile(samples, 2.5)),
                     "high": float(np.percentile(samples, 97.5)),
                     "trials": int(total)}

    # ---- 报告
    lines = ["# FBCCA 滤波与子带联合选择", ""]
    lines.append("- 生成时间：{}".format(time.strftime("%Y-%m-%d %H:%M:%S")))
    lines.append("- 参与 run（{} 个）：{}".format(
        len(runs), "、".join("{}（{} 试次）".format(name, len(data["labels"]))
                            for name, data in runs.items())))
    lines.append("- 窗长：{}；主口径 {:.2f}s".format(
        " / ".join("{:.2f}".format(value) for value in windows), primary_window))
    lines.append("- 延迟 {:.3f}s，谐波数 {}，陷波 {:.0f} Hz".format(
        args.latency, args.harms, config.SSVEP_NOTCH_FREQ_HZ))
    lines.append("- 探针子带：{}".format(
        " ".join("{:g}-{:g}".format(a, b) for a, b in probe)))
    lines.append("- 滤波网格 {} 组，子带配置 {} 个，门槛 {:.2f}".format(
        len(filter_grid), len(subband_rows), args.gate))
    lines.append("")
    lines.append("## 阶段 1：滤波排名")
    lines.append("")
    lines.append("| 带通低 | 带通高 | Q | 均值 | 最差 | " + " | ".join(runs) + " |")
    lines.append("|---|---|---|---|---|" + "---|" * len(runs))
    for row in filter_rows:
        lines.append("| {:g} | {:g} | {:g} | {:.4f} | {:.4f} | {} |".format(
            row["low"], row["high"], row["quality"], row["mean"], row["worst"],
            " | ".join("{:.3f}".format(row["values"][name]) for name in runs)))
    lines.append("")
    if subband_rows:
        lines.append("## 阶段 2：子带排名（前 {} 名）".format(args.top))
        lines.append("")
        lines.append("| 滤波(低,高,Q) | 子带 | 均值 | 最差 | " + " | ".join(runs) + " |")
        lines.append("|---|---|---|---|" + "---|" * len(runs))
        for row in subband_rows[:args.top]:
            lines.append("| ({:g},{:g},{:g}) | {} | {:.4f} | {:.4f} | {} |".format(
                row["filter"][0], row["filter"][1], row["filter"][2],
                " ".join("{:g}-{:g}".format(a, b) for a, b in row["config"]),
                row["mean"], row["worst"],
                " | ".join("{:.3f}".format(row["values"][name]) for name in runs)))
        lines.append("")
    lines.append("## 阶段 3：泛用性")
    lines.append("")
    lines.append("通过门槛（任一批次 ≥ {:.2f}）的候选：{} 个".format(
        args.gate, len(candidates)))
    lines.append("")
    if loro_rows:
        lines.append("留一 run：")
        lines.append("")
        for row in loro_rows:
            lines.append("- 留出 {}：选 {}；训练均值 {:.4f}，留出 {:.4f}".format(
                row["held_out"], row["chosen"], row["train_mean"], row["held_out_value"]))
        lines.append("")
    if lodo_rows:
        lines.append("留一数据集：")
        lines.append("")
        for row in lodo_rows:
            lines.append("- 留出 {}：选 {}；训练均值 {:.4f}，留出 {:.4f}".format(
                row["held_out_group"], row["chosen"], row["train_mean"],
                row["held_out_mean"]))
        lines.append("")
    if bootstrap:
        lines.append("bootstrap（{} 试次）：{:.4f}，95% CI [{:.4f}, {:.4f}]".format(
            bootstrap["trials"], bootstrap["accuracy"],
            bootstrap["low"], bootstrap["high"]))
        lines.append("")
    lines.append("## 推荐配置")
    lines.append("")
    if candidates:
        best = candidates[0]
        lines.append("- {}：主口径均值 {:.4f}，最差 {:.4f}".format(
            describe(best), best["mean"], best["worst"]))
        lines.append("- 逐批：{}".format(
            "、".join("{} {:.3f}".format(name, best["values"][name]) for name in runs)))
    else:
        lines.append("- 没有候选通过门槛，建议放宽 --gate 或扩大网格")
    lines.append("")

    report_path = output_dir / "filter_bank_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    result = {
        "filter_rows": filter_rows,
        "subband_rows": subband_rows[:args.top],
        "candidates": candidates[:args.top],
        "loro": loro_rows, "lodo": lodo_rows, "bootstrap": bootstrap,
        "windows": windows, "primary_window": primary_window,
        "runs": {name: int(len(data["labels"])) for name, data in runs.items()},
        "args": {key: value for key, value in vars(args).items()},
    }
    (output_dir / "filter_bank_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    snippet = ["# 由 tools/select_filter_bank.py 生成"]
    if candidates:
        best = candidates[0]
        snippet.append("# {}".format(describe(best)))
        snippet.append("PIANO_COMPARE_BANDPASS_LOW_HZ = {:g}".format(best["filter"][0]))
        snippet.append("PIANO_COMPARE_BANDPASS_HIGH_HZ = {:g}".format(best["filter"][1]))
        snippet.append("SSVEP_NOTCH_QUALITY_FACTOR = {:g}".format(best["filter"][2]))
        if best["config"]:
            snippet.append("FBCCA_SUB_BANDS_HZ = (")
            for low, high in best["config"]:
                snippet.append("    ({:g}, {:g}),".format(low, high))
            snippet.append(")")
    else:
        snippet.append("# 没有候选通过门槛")
    (output_dir / "filter_bank_snippet.py").write_text(
        "\n".join(snippet) + "\n", encoding="utf-8")

    cache.save()
    log("")
    log("报告：{}".format(report_path))
    if candidates:
        best = candidates[0]
        log("推荐：{}；均值 {:.4f} 最差 {:.4f}".format(
            describe(best), best["mean"], best["worst"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())