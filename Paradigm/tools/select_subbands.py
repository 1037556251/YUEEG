# -*- coding: utf-8 -*-
"""FBCCA 子带选择工具：多数据集联合搜索 + 泛用性验证。

只调 FBCCA 的子带（数量、每带低/高截止），谐波数、权重、通道、窗长一律不动。
把「在两个（或多个）采集批次上同时表现好、且换批次仍成立」作为选择标准，
避免只贴合单次采集的过拟合配置。

算法要点
    1. FBCCA 融合逐子带独立：rho = Σ_i w_i·r_i²。因此先把候选子带并集里
       每个带的 7 频相关系数向量缓存下来，任意配置只需加权融合 + argmax，
       网格规模不再影响算力，数值与 fbcca_realtime_features 逐位一致。
    2. 联合指标：所有 run 的准确率均值；硬门槛：任一 run 不得低于 --gate。
    3. 泛用性三道检验：留一 run（LORO）、留一数据集（LODO）、平台性
       （邻域配置平均分，防单点尖峰），另给试次级 bootstrap 置信区间。

命名约定
    run 名格式为 <数据集>-<范式>，例如 3-block、4-circles。
    LODO 按名字里第一个 "-" 之前的部分分组；不符合该格式时跳过 LODO。

    运行示例（在项目根目录运行，一条命令一行）
    # 3、4 号两组数据，block 与 circles 参与（ring 不参与）
    python tools/select_subbands.py --run 3-block=data_save/piano_compare/piano_block_3.npz --run 3-circles=data_save/piano_compare/piano_circles_3.npz --run 4-block=data_save/piano_compare/piano_block_4.npz --run 4-circles=data_save/piano_compare/piano_circles_4.npz

    # 换数据集只改 --run；只换窗长或门槛就改对应参数
    python tools/select_subbands.py --run 5-block=... --run 5-circles=... --windows 2.0 2.5 3.0 --primary-window 2.5 --gate 0.7

    # 同一批数据改网格参数时复用缓存，省掉算相关系数的几分钟
    python tools/select_subbands.py ... --cache <上次输出目录>/subband_cache.npz

输出
    <output>/subband_selection_report.md   人看的报告
    <output>/subband_selection_result.json 机器读的结果（含全部候选分数）
    <output>/subband_cache.npz             单带相关系数缓存
"""

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import config
from src import FBCCA2
from ssvep_analysis import load_run, create_output_directory

DEFAULT_KS = (2, 3, 4, 5, 6, 7)
DEFAULT_LO0S = (2.0, 4.0, 6.0)
DEFAULT_STEPS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
DEFAULT_HIGHS = (24.0, 28.0, 32.0, 36.0, 40.0, 45.0)
DEFAULT_LOWS = tuple(float(v) for v in range(2, 34, 2)) + (13.0,)


def parse_run_specs(specs):
    """把 --run 参数解析成 [(名字, 路径)]；支持 NAME=PATH 或纯 PATH。"""
    runs = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = Path(path).stem
        name = name.strip()
        path = Path(path.strip())
        if not path.is_file():
            raise ValueError("找不到采集文件：{}".format(path))
        if any(existing == name for existing, _ in runs):
            raise ValueError("run 名字重复：{}".format(name))
        runs.append((name, path))
    if len(runs) < 2:
        raise ValueError("至少需要两个 run 才能做联合搜索（跨批次才谈得上泛用性）")
    return runs


def load_epochs(path, windows, latency_seconds):
    """按独立试次切出各窗长的 EEG 段，返回 (段数据, 标签, 频率, 采样率, 元数据)。"""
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
    eeg = run["eeg"]

    segments = np.full(
        (len(run["epochs"]), len(windows), eeg.shape[0], max_samples), np.nan
    )
    labels = np.full(len(run["epochs"]), -1, dtype=np.int64)
    for index, epoch in enumerate(run["epochs"]):
        if epoch["true_index"] is None:
            continue
        labels[index] = int(epoch["true_index"])
        start = int(epoch["start_index"]) + latency_samples
        available = int(epoch["end_index"]) - start
        offset = start - base
        for window_index, seconds in enumerate(windows):
            number = int(round(sample_rate * seconds))
            if available < number:
                continue
            chunk = eeg[:, offset:offset + number]
            if chunk.shape[1] != number:
                continue
            segments[index, window_index, :, :number] = chunk
    keep = labels >= 0
    return segments[keep], labels[keep], frequencies, sample_rate, run["metadata"]


def build_bands(lows, highs):
    """候选子带并集，剔除低截止不低于高截止的无效组合。"""
    bands = []
    for low in lows:
        for high in highs:
            if low + 2.0 <= high:
                bands.append((float(low), float(high)))
    if not bands:
        raise ValueError("候选子带为空，请检查 --lows/--highs")
    return bands


def build_grid(ks, lo0s, steps, highs, band_set):
    """按等差数列枚举配置：第 i 带 low = lo0 + i·step，所有带共用 high。"""
    grid = []
    for k in ks:
        for lo0 in lo0s:
            for step in steps:
                lows = tuple(lo0 + index * step for index in range(k))
                if any(low not in {low for low, _ in band_set} for low in lows):
                    continue
                for high in highs:
                    if lows[-1] + 2.0 > high:
                        continue
                    config_tuple = tuple((low, high) for low in lows)
                    if all(band in band_set for band in config_tuple) and \
                            config_tuple not in grid:
                        grid.append(config_tuple)
    if not grid:
        raise ValueError("搜索网格为空，请放宽 --ks/--lo0s/--steps/--highs")
    return grid


def compute_cache(runs, bands, windows, harms, log):
    """缓存每个 (run, 试次, 窗, 带) 的 7 频相关系数。"""
    cache = {}
    for name, (segments, labels, frequencies, sample_rate) in runs.items():
        if not np.isclose(sample_rate, 500.0):
            raise ValueError(
                "{} 采样率 {} Hz，本工具按 500 Hz 目标采样率统计".format(name, sample_rate)
            )
        started = time.time()
        per_band = np.full(
            (len(labels), len(windows), len(bands), len(frequencies)), np.nan
        )
        references = {}
        for window_index, seconds in enumerate(windows):
            number = int(round(sample_rate * seconds))
            references[window_index] = FBCCA2.cca_reference(
                list(frequencies), sample_rate, number, harms
            )
        for band_index, band in enumerate(bands):
            for window_index, seconds in enumerate(windows):
                number = int(round(sample_rate * seconds))
                reference = references[window_index]
                for trial_index in range(len(labels)):
                    chunk = segments[trial_index, window_index, :, :number]
                    if not np.isfinite(chunk).all():
                        continue
                    filtered = FBCCA2.filterbank(chunk, sample_rate, 1, [band])[0]
                    _, scores = FBCCA2.my_cca(filtered, reference)
                    per_band[trial_index, window_index, band_index, :] = scores
            if band_index % 10 == 0:
                log("    {} 带 {:>3}/{}  {:>4.0f}s".format(
                    name, band_index + 1, len(bands), time.time() - started))
        cache[name] = per_band
        log("  {} 完成：{} 试次，{:.0f}s".format(name, len(labels), time.time() - started))
    return cache


def fuse_scores(per_band, window_index, band_indices):
    """按 FBCCA 权重融合：w_i = i^-1.25 + 0.25，i 从 1 开始。"""
    coefficients = np.asarray(
        [(index + 1) ** -1.25 + 0.25 for index in range(len(band_indices))],
        dtype=np.float64,
    )
    sub = per_band[:, window_index, band_indices, :] ** 2
    valid = np.isfinite(sub)
    scores = np.nansum(
        np.where(valid, sub, 0.0) * coefficients[None, :, None], axis=1
    )
    scores[np.sum(valid, axis=1) == 0] = -1.0
    return scores


class Evaluator(object):
    """给定运行集合与缓存，回答任意配置的逐 run 准确率。"""

    def __init__(self, cache, labels, band_index, frequencies_count):
        self.cache = cache
        self.labels = labels
        self.band_index = band_index
        self.frequencies_count = frequencies_count

    def run_names(self):
        return list(self.cache.keys())

    def correctness(self, names, config_tuple, window_index):
        indices = [self.band_index[band] for band in config_tuple]
        result = {}
        for name in names:
            per_band = self.cache[name]
            scores = fuse_scores(per_band, window_index, indices)
            predicted = np.argmax(scores, axis=1)
            valid = np.isfinite(per_band[:, window_index, indices[0], 0])
            result[name] = (predicted == self.labels[name]) & valid
        return result

    def accuracy(self, names, config_tuple, window_index):
        correctness = self.correctness(names, config_tuple, window_index)
        return {name: float(ok.mean()) for name, ok in correctness.items()}


def summarise(accuracies, names):
    values = np.asarray([accuracies[name] for name in names], dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def plateau_score(config_tuple, scores):
    """邻域平均分：K±1、起始 low±1 格、步长±1 格、high±1 格。"""
    k = len(config_tuple)
    lo0 = config_tuple[0][0]
    high = config_tuple[0][1]
    step = config_tuple[1][0] - config_tuple[0][0] if k > 1 else 2.0
    neighbours = []
    for kk in (k - 1, k, k + 1):
        if kk < 2:
            continue
        for low0 in (lo0 - 2.0, lo0, lo0 + 2.0):
            for st in (step - 1.0, step, step + 1.0):
                if st <= 0:
                    continue
                for high_shift in (-4.0, 0.0, 4.0):
                    hh = high + high_shift
                    candidate = tuple((low0 + i * st, hh) for i in range(kk))
                    if candidate in scores:
                        neighbours.append(scores[candidate]["mean"])
    if not neighbours:
        return 0.0, 0
    return float(np.mean(neighbours)), len(neighbours)


def bootstrap_difference(correctness_a, correctness_b, repeats, seed=20240101):
    """试次级分层 bootstrap：返回 (B-A 的 95% 区间, P(B>A))。"""
    random = np.random.default_rng(seed)
    names = list(correctness_a.keys())
    diffs = np.empty(repeats)
    for index in range(repeats):
        values_a, values_b = [], []
        for name in names:
            ok_a = correctness_a[name]
            ok_b = correctness_b[name]
            drawn = random.integers(0, len(ok_a), len(ok_a))
            values_a.append(ok_a[drawn].mean())
            values_b.append(ok_b[drawn].mean())
        diffs[index] = np.mean(values_b) - np.mean(values_a)
    return (float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)),
            float((diffs > 0).mean()))


def dataset_of(name):
    """按 <数据集>-<范式> 取数据集标签；不符合格式返回 None。"""
    return name.split("-", 1)[0] if "-" in name else None


def format_config(config_tuple):
    return "K={} ".format(len(config_tuple)) + " ".join(
        "{:g}-{:g}".format(low, high) for low, high in config_tuple)


def config_snippet(config_tuple):
    pairs = ", ".join("({:.1f}, {:.1f})".format(low, high) for low, high in config_tuple)
    return "FBCCA_SUB_BANDS_HZ = ({},)".format(pairs)


def write_report(path, args, runs_names, bands, grid, ranked, scores, selected,
                 loro_rows, lodo_rows, bootstrap, plateau, per_class,
                 labels_count, window_labels, reference_rows, plateau_lookup,
                 primary_index):
    lines = []
    add = lines.append
    add("# FBCCA 子带选择报告\n")
    add("生成时间：{}".format(time.strftime("%Y-%m-%d %H:%M:%S")))
    add("")
    add("## 口径")
    add("")
    add("- 数据：{}".format("、".join(runs_names)))
    add("- 窗长：{}（主评 {} s）".format(
        "、".join("{:g}s".format(window) for window in args.windows), args.primary_window))
    add("- 视觉延迟：{:g}s；谐波数：{}；候选子带：{} 个；候选配置：{} 个".format(
        args.latency, args.harms, len(bands), len(grid)))
    add("- 硬门槛：任一 run 准确率不低于 {:.2f}；只改子带，权重/通道/窗长未动".format(args.gate))
    add("")
    add("## 选中配置")
    add("")
    add("`{}`".format(format_config(selected)))
    add("")
    add("```python")
    add(config_snippet(selected))
    add("```")
    add("")
    for window_index, window_label in enumerate(window_labels):
        accuracies = scores[(selected, window_index)]
        add("- {}：{}｜均值 {:.3f}｜最差 {:.3f}".format(
            window_label,
            " ".join("{} {:.3f}".format(name, accuracies[name]) for name in runs_names),
            scores[(selected, window_index)]["mean"],
            scores[(selected, window_index)]["min"]))
    add("")
    add("## 留一 run 交叉验证（LORO）")
    add("")
    add("| 留出 run | 被选配置 | 并列第一数 | 留出准确率 | 该配置全量均值 |")
    add("|---|---|---|---|---|")
    for held, picked, held_accuracy, tied_count in loro_rows:
        add("| {} | {} | {} | {:.3f} | {:.3f} |".format(
            held, format_config(picked), tied_count, held_accuracy,
            scores[(picked, primary_index)]["mean"]))
    add("")
    add("## 留一数据集（LODO）")
    add("")
    if lodo_rows:
        add("| 训练于 | 被选配置 | 另一数据集均值 |")
        add("|---|---|---|")
        for held, picked, held_accuracy in lodo_rows:
            add("| {} | {} | {:.3f} |".format(
                held, format_config(picked), held_accuracy))
    else:
        add("run 名不符合 `<数据集>-<范式>` 格式，本次跳过。")
    add("")
    add("## 与基线配置的 bootstrap")
    add("")
    for label, (low, high, probability) in bootstrap:
        add("- {}：差值 95% 区间 [{:+.3f}, {:+.3f}]，P(新配置更好)={:.3f}".format(
            label, low, high, probability))
    add("")
    add("## 平台性")
    add("")
    add("选中的配置邻域平均分 {:.3f}（邻域 {} 个配置，主窗长口径）。".format(
        plateau[0], plateau[1]))
    add("")
    add("## 前 {} 名（按主窗长均值）".format(args.top))
    add("")
    add("| # | 配置 | 均值 | 最差 | 平台均值 |")
    add("|---|---|---|---|---|")
    for index, candidate in enumerate(ranked[:args.top], 1):
        add("| {} | {} | {:.3f} | {:.3f} | {:.3f} |".format(
            index, format_config(candidate), scores[(candidate, primary_index)]["mean"],
            scores[(candidate, primary_index)]["min"], plateau_lookup[candidate][0]))
    add("")
    add("## 参照配置")
    add("")
    add("| 配置 | 均值 | 最差 |")
    add("|---|---|---|")
    for name, config_tuple in reference_rows:
        if (config_tuple, primary_index) in scores:
            add("| {} | {:.3f} | {:.3f} |".format(
                name, scores[(config_tuple, primary_index)]["mean"],
                scores[(config_tuple, primary_index)]["min"]))
    add("")
    add("## 逐键命中（选中的配置，主窗长）")
    add("")
    add("| run | " + " | ".join("类{}".format(index) for index in range(labels_count)) + " |")
    add("|---|" + "---|" * labels_count)
    for name in runs_names:
        add("| {} | ".format(name) + " | ".join(
            str(int(hit)) for hit in per_class[name]) + " |")
    add("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def select_subbands(options):
    """完整的搜索与验证流程，返回选中配置。"""
    def log(message):
        print(message, flush=True)

    run_specs = parse_run_specs(options.run)
    log("读取 {} 个 run…".format(len(run_specs)))
    loaded = {}
    for name, path in run_specs:
        segments, labels, frequencies, sample_rate, metadata = load_epochs(
            path, options.windows, options.latency)
        loaded[name] = (segments, labels, frequencies, sample_rate)
        log("  {}：{} 试次，{} 通道，{} Hz，{} 个目标".format(
            name, len(labels), segments.shape[2], sample_rate, len(frequencies)))
    # 各 run 的频率集合可能相同但顺序不同（例如 config 里重排过顺序），
    # 统一按频率升序重排，并把标签一起重映射，这样逐键统计才可比。
    ordered = {}
    reference_frequencies = None
    for name, (segments, labels, frequencies, sample_rate) in loaded.items():
        frequencies = np.asarray(frequencies, dtype=np.float64)
        labels = np.asarray(labels)
        order = np.argsort(frequencies, kind="stable")
        sorted_frequencies = frequencies[order]
        if reference_frequencies is None:
            reference_frequencies = sorted_frequencies
        elif (reference_frequencies.shape != sorted_frequencies.shape
              or not np.allclose(reference_frequencies, sorted_frequencies)):
            raise ValueError("各 run 的目标频率集合不一致，无法联合搜索：{}".format(name))
        remap = np.empty(len(frequencies), dtype=labels.dtype)
        remap[order] = np.arange(len(frequencies), dtype=labels.dtype)
        ordered[name] = (segments, remap[labels], sorted_frequencies, sample_rate)
    loaded = ordered
    if len(set(np.round(reference_frequencies, 6))) != len(reference_frequencies):
        raise ValueError("目标频率集合里有重复频点，无法逐键统计")

    bands = build_bands(options.lows, options.highs)
    band_index = {band: index for index, band in enumerate(bands)}
    grid = build_grid(options.ks, options.lo0s, options.steps, options.highs,
                      set(bands))
    log("候选子带 {} 个，候选配置 {} 个".format(len(bands), len(grid)))

    output_directory = Path(options.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    cache_path = (Path(options.cache) if options.cache
                  else output_directory / "subband_cache.npz")
    if cache_path and cache_path.is_file() and not options.rebuild_cache:
        log("复用缓存 {}".format(cache_path))
        archive = np.load(cache_path, allow_pickle=False)
        cached_bands = [tuple(map(float, pair)) for pair in archive["bands"]]
        cached_windows = tuple(float(value) for value in archive["windows"])
        if cached_bands != bands or cached_windows != tuple(options.windows):
            raise ValueError(
                "缓存里的候选子带或窗长与本次参数不一致，请加 --rebuild-cache")
        cache = {name: archive[name] for name, _ in run_specs}
    else:
        log("计算单带相关系数缓存（约 {} s）…".format(
            max(60, len(bands) * len(run_specs) * 2)))
        cache = compute_cache(loaded, bands, options.windows, options.harms, log)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                bands=np.asarray(bands, dtype=np.float64),
                windows=np.asarray(options.windows, dtype=np.float64),
                **{name: cache[name] for name, _ in run_specs})
            log("缓存写出 {}".format(cache_path))

    labels = {name: loaded[name][1] for name, _ in run_specs}
    frequencies_count = len(reference_frequencies)
    evaluator = Evaluator(cache, labels, band_index, frequencies_count)
    runs_names = [name for name, _ in run_specs]
    window_labels = ["{:.2f}s".format(window) for window in options.windows]

    scores = {}
    for config_tuple in grid:
        for window_index in range(len(options.windows)):
            accuracies = evaluator.accuracy(runs_names, config_tuple, window_index)
            entry = summarise(accuracies, runs_names)
            entry.update(accuracies)
            scores[(config_tuple, window_index)] = entry

    primary = options.primary_window
    if primary not in options.windows:
        raise ValueError("--primary-window 必须是 --windows 之一")
    primary_index = list(options.windows).index(primary)

    single_scores = {config_tuple: scores[(config_tuple, primary_index)]
                     for config_tuple in grid}
    candidates = [config_tuple for config_tuple in grid
                  if single_scores[config_tuple]["min"] >= options.gate]
    log("过硬门槛（最差 run >= {:.2f}）的配置 {} 个".format(options.gate, len(candidates)))
    if not candidates:
        log("没有配置过硬门槛，退回按均值排序并在报告里标注风险")
        candidates = list(grid)
    ranked = sorted(candidates, key=lambda cfg: -single_scores[cfg]["mean"])
    head = ranked[:options.top]

    # 留一 run：每折保留并列第一的全部配置（准确率按 1/试次数 离散，容易出现 0.0001 级并列）
    loro_rows = []
    fold_tops = []
    for held in runs_names:
        others = [name for name in runs_names if name != held]
        fold_score = {}
        for config_tuple in candidates:
            fold_score[config_tuple] = float(np.mean([
                evaluator.accuracy(others, config_tuple, primary_index)[name]
                for name in others]))
        best = max(fold_score.values())
        tied = [cfg for cfg, value in fold_score.items() if value >= best - 1e-9]
        fold_tops.append(set(tied))
        picked = max(tied, key=lambda cfg: single_scores[cfg]["mean"])
        held_accuracy = evaluator.accuracy([held], picked, primary_index)[held]
        loro_rows.append((held, picked, held_accuracy, len(tied)))
    common = set.intersection(*fold_tops) if fold_tops else set()
    loro_common = [cfg for cfg in common if cfg in head]

    datasets = {}
    for name in runs_names:
        dataset = dataset_of(name)
        if dataset is None:
            datasets = {}
            break
        datasets.setdefault(dataset, []).append(name)
    lodo_rows = []
    if len(datasets) >= 2:
        for held_dataset, held_runs in datasets.items():
            train = [name for name in runs_names if name not in held_runs]
            if not train:
                continue
            train_score = {cfg: float(np.mean([
                evaluator.accuracy(train, cfg, primary_index)[name] for name in train]))
                for cfg in candidates}
            best_train = max(train_score.values())
            picked = max((cfg for cfg, value in train_score.items()
                          if value >= best_train - 1e-9),
                         key=lambda cfg: single_scores[cfg]["mean"])
            held_accuracy = float(np.mean(
                [evaluator.accuracy(held_runs, picked, primary_index)[name]
                 for name in held_runs]))
            lodo_rows.append((held_dataset, picked, held_accuracy))

    if loro_common:
        selected = max(loro_common,
                       key=lambda cfg: (single_scores[cfg]["mean"],
                                        plateau_score(cfg, single_scores)[0]))
        reason = "留一 run 各折并列第一的交集，按全量均值裁决"
    else:
        votes = {}
        for fold in fold_tops:
            for cfg in fold:
                votes[cfg] = votes.get(cfg, 0) + 1
        voted = [cfg for cfg in candidates if votes.get(cfg, 0) > 0]
        if voted:
            # 票数优先，其次全量均值、最差 run、平台性；
            # 不再要求「≥半数折」的多数票门槛，避免并列分散时把高均值配置挡掉。
            selected = max(voted, key=lambda cfg: (
                votes[cfg], single_scores[cfg]["mean"],
                single_scores[cfg]["min"], plateau_score(cfg, single_scores)[0]))
            reason = "留一 run 票数裁决（{}/{} 折选中）".format(
                votes[selected], len(fold_tops))
        else:
            selected = max(candidates, key=lambda cfg: (
                single_scores[cfg]["mean"], single_scores[cfg]["min"],
                plateau_score(cfg, single_scores)[0]))
            reason = "无有效票，按全量均值/最差 run/平台性裁决"
        # 旧规则（≥半数票，否则前 N 名平台性）只做对照，不参与选择
        legacy_votes = {}
        for fold in fold_tops:
            for cfg in fold:
                legacy_votes[cfg] = legacy_votes.get(cfg, 0) + 1
        legacy_frequent = [cfg for cfg in head
                           if legacy_votes.get(cfg, 0) * 2 >= len(fold_tops)]
        if legacy_frequent:
            legacy = max(legacy_frequent, key=lambda cfg: (
                legacy_votes[cfg], single_scores[cfg]["mean"]))
        else:
            legacy = max(head, key=lambda cfg: plateau_score(cfg, single_scores)[0])
        if legacy != selected:
            log("旧规则（多数票门槛）会选：{}（均值 {:.3f}、最差 {:.3f}）".format(
                format_config(legacy), single_scores[legacy]["mean"],
                single_scores[legacy]["min"]))
    plateau = plateau_score(selected, single_scores)
    log("选中（{}）：{}".format(reason, format_config(selected)))

    reference_rows = []
    if options.reference_config:
        for item in options.reference_config:
            config_tuple = tuple(
                (float(pair.split(":")[0]), float(pair.split(":")[1]))
                for pair in item.split(","))
            reference_rows.append(("指定参照 {}".format(item), config_tuple))
    current = tuple((float(low), float(high)) for low, high in config.FBCCA_SUB_BANDS_HZ)
    if all(band in band_index for band in current):
        reference_rows.append(("当前 config.FBCCA_SUB_BANDS_HZ", current))
    for name, config_tuple in reference_rows:
        if config_tuple in single_scores:
            continue
        if not all(band in band_index for band in config_tuple):
            continue
        for window_index in range(len(options.windows)):
            accuracies = evaluator.accuracy(runs_names, config_tuple, window_index)
            entry = summarise(accuracies, runs_names)
            entry.update(accuracies)
            scores[(config_tuple, window_index)] = entry
        single_scores[config_tuple] = scores[(config_tuple, primary_index)]

    bootstrap_rows = []
    for name, config_tuple in reference_rows:
        if config_tuple == selected or config_tuple not in single_scores:
            continue
        ok_selected = evaluator.correctness(runs_names, selected, primary_index)
        ok_reference = evaluator.correctness(runs_names, config_tuple, primary_index)
        low, high, probability = bootstrap_difference(
            ok_reference, ok_selected, options.bootstrap)
        bootstrap_rows.append(("{} → 选中".format(name), (low, high, probability)))

    per_class = {}
    selection_ok = evaluator.correctness(runs_names, selected, primary_index)
    for name in runs_names:
        ok = selection_ok[name]
        truth = labels[name]
        per_class[name] = [int(np.sum(ok & (truth == class_index))) for class_index in range(
            frequencies_count)]

    class_counts = [int(np.sum(labels[run_specs[0][0]] == index))
                    for index in range(frequencies_count)]

    plateau_lookup = {cfg: plateau_score(cfg, single_scores) for cfg in grid}
    write_report(
        output_directory / "subband_selection_report.md", options, runs_names,
        bands, grid, ranked, scores, selected, loro_rows, lodo_rows, bootstrap_rows,
        plateau, per_class, frequencies_count, window_labels, reference_rows,
        plateau_lookup, primary_index)
    result = {
        "selected": [[float(low), float(high)] for low, high in selected],
        "snippet": config_snippet(selected),
        "reason": reason,
        "windows": [float(window) for window in options.windows],
        "primary_window": float(primary),
        "gate": float(options.gate),
        "harms": int(options.harms),
        "latency": float(options.latency),
        "runs": runs_names,
        "class_counts": class_counts,
        "scores": [
            {
                "config": [[float(low), float(high)] for low, high in config_tuple],
                "window": float(options.windows[window_index]),
                "mean": entry["mean"],
                "min": entry["min"],
                "per_run": {name: entry[name] for name in runs_names},
            }
            for (config_tuple, window_index), entry in scores.items()
        ],
        "loro": [{"held": held, "config": [[float(low), float(high)] for low, high in picked],
                  "accuracy": held_accuracy, "ties": tied_count}
                 for held, picked, held_accuracy, tied_count in loro_rows],
        "lodo": [{"held": held, "config": [[float(low), float(high)] for low, high in picked],
                  "accuracy": held_accuracy} for held, picked, held_accuracy in lodo_rows],
        "plateau": {"mean": plateau[0], "count": plateau[1]},
        "bootstrap": [{"label": label, "low": low, "high": high, "probability": probability}
                      for label, (low, high, probability) in bootstrap_rows],
    }
    (output_directory / "subband_selection_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_directory / "subband_config_snippet.py").write_text(
        "# 由 tools/select_subbands.py 于 {} 选出\n{}\n".format(
            time.strftime("%Y-%m-%d %H:%M:%S"), config_snippet(selected)),
        encoding="utf-8")

    log("")
    log("选中配置：{}".format(format_config(selected)))
    log("复制到 config.py：")
    log("  " + config_snippet(selected))
    log("报告：{}".format((output_directory / "subband_selection_report.md").resolve()))
    return selected


def build_parser():
    parser = argparse.ArgumentParser(
        description="FBCCA 子带选择：多数据集联合搜索 + 留一验证")
    parser.add_argument("--run", action="append", required=True,
                        metavar="NAME=PATH",
                        help="采集文件，可重复；NAME 建议用 <数据集>-<范式>")
    parser.add_argument("--output", default=None,
                        help="输出目录，默认 results/subband_select_<时间戳>")
    parser.add_argument("--windows", type=float, nargs="+",
                        default=[2.0, 2.5, 3.0],
                        help="评估窗长（秒），非主评窗长只作副表报出")
    parser.add_argument("--primary-window", type=float, default=2.5,
                        help="主评窗长，必须是 --windows 之一")
    parser.add_argument("--latency", type=float,
                        default=float(config.PIANO_COMPARE_LATENCY_SECONDS),
                        help="视觉延迟（秒）")
    parser.add_argument("--harms", type=int,
                        default=int(config.PIANO_SSVEP_NUM_HARMONICS),
                        help="谐波数，默认取 config")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--lo0s", type=float, nargs="+", default=list(DEFAULT_LO0S),
                        help="每套配置第一个子带的低截止候选")
    parser.add_argument("--steps", type=float, nargs="+", default=list(DEFAULT_STEPS),
                        help="相邻子带低截止的步长候选")
    parser.add_argument("--highs", type=float, nargs="+", default=list(DEFAULT_HIGHS),
                        help="所有子带共用的高截止候选")
    parser.add_argument("--lows", type=float, nargs="+", default=list(DEFAULT_LOWS),
                        help="候选子带并集的低截止网格")
    parser.add_argument("--gate", type=float, default=0.65,
                        help="硬门槛：任一 run 的主窗长准确率不得低于该值")
    parser.add_argument("--top", type=int, default=20,
                        help="平台性只在均值前 N 名里挑")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap 重采样次数，0 表示跳过")
    parser.add_argument("--cache", default=None, help="单带缓存文件路径")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="忽略已有缓存重新计算")
    parser.add_argument("--reference-config", action="append", default=None,
                        metavar="LOW:HIGH,...",
                        help="额外参照配置，如 4:45,6:45,8:45,10:45")
    return parser


def main(argv=None):
    """命令行入口。"""
    options = build_parser().parse_args(argv)
    if options.output is None:
        options.output = str(create_output_directory(
            ROOT / "results", "subband_select_{}".format(time.strftime("%Y%m%d_%H%M%S"))))
    options.windows = tuple(float(value) for value in options.windows)
    if any(window <= 0 for window in options.windows):
        raise ValueError("--windows 必须为正数")
    if options.bootstrap < 0:
        raise ValueError("--bootstrap 不能为负")
    select_subbands(options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
