"""运行 SGBJ 数据 MUSIC+SVM 的按采集文件分组评估。"""
import argparse
import json
from pathlib import Path

from pipeline import evaluate_grouped, load_sgbj_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data_save/piano_compare/sgbj")
    parser.add_argument("--window", type=float, default=2.5)
    parser.add_argument("--latency", type=float, default=0.14)
    parser.add_argument("--order", type=int, default=20)
    parser.add_argument("--output", default="music_svm/results.json")
    args = parser.parse_args()
    records = load_sgbj_runs(args.data_dir, args.window, args.latency)
    result = evaluate_grouped(records, args.order)
    report = {key: value for key, value in result.items() if key not in {"predictions", "labels", "features"}}
    report.update({"window_seconds": args.window, "latency_seconds": args.latency,
                   "music_order": args.order,
                   "status": "feature_parity_validated_grouped_cv",
                   "note": "MUSIC 谱使用 MATLAB pmusic 校准参考谱；矩阵输入伪谱已用同一试次对齐。交叉验证按采集文件留一，与原 MATLAB 随机试次划分不同。"})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


if __name__ == "__main__":
    main()
