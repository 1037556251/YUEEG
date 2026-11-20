# -*- coding: utf-8 -*-
"""从简谱文本生成 piano_ssvep.py 可导入的曲谱 TXT。

旋律默认每音一拍，伴奏默认每音半拍；0 是休止，- 延长前音一拍，数字后 : 分数指定拍数。
高八度在数字后加 '，低八度加逗号，例如 1'、1,；升降号写作 #4、b7。
"""

import argparse
import os
import re
import sys
import unicodedata

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from piano_score import (
    ACCOMPANIMENT_DEFAULT_DURATION, chord_midis_or_root, infer_chords_from_accompaniment, parse_chord_groups,
    parse_jianpu, parse_score, render_score,
)

TEMPLATE = """TITLE=未命名曲目
KEY=C
TEMPO=80
BEATS=4
CHORDS=
JIANPU=
ACCOMPANIMENT=
"""


def read_builder_input(path):
    with open(path, "r", encoding="utf-8-sig") as source:
        lines = source.read().splitlines()
    fields = {}
    for line_no, raw in enumerate(lines, 1):
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("第 {} 行应为 KEY=VALUE 格式".format(line_no))
        name, value = line.split("=", 1)
        name = name.strip().upper()
        if name in fields:
            raise ValueError("字段重复：{}".format(name))
        fields[name] = value.strip()
    required = ("JIANPU",)
    missing = [field for field in required if field not in fields]
    if missing:
        raise ValueError("缺少必填字段：{}".format(", ".join(missing)))
    if not fields.get("CHORDS", "").strip() and not fields.get("ACCOMPANIMENT", "").strip():
        raise ValueError("CHORDS 和 ACCOMPANIMENT 至少填写一项")
    return fields


def _source_text(title, key, tempo, beats, chords, jianpu, accompaniment=""):
    """把界面字段整理为可再次打开编辑的源文件。"""
    return "TITLE={}\nKEY={}\nTEMPO={}\nBEATS={}\nCHORDS={}\nJIANPU={}\nACCOMPANIMENT={}\n".format(
        title, key, tempo, beats, chords.strip().replace("\n", " | "),
        jianpu.strip().replace("\n", " | "),
        accompaniment.strip().replace("\n", " | "),
    )


def extract_jianpu_tokens(text):
    """从 OCR 行文本中提取数字简谱符号并规范八度标点。"""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        "," if unicodedata.name(char, "").endswith("DOT BELOW") else char
        for char in text
        if not (unicodedata.combining(char) and
                not unicodedata.name(char, "").endswith("DOT BELOW"))
        and unicodedata.category(char) != "Cf"
    )
    normalized = (text.translate(str.maketrans(
                      "０１２３４５６７＋﹢⁺", "01234567+++")).replace("－", "-")
                  .replace("–", "-").replace("—", "-")
                  .replace("丨", "|").replace("│", "|").replace("┃", "|")
                  .replace("’", "'").replace("‘", "'")
                  .replace("·", ".").replace("•", "."))
    normalized = re.sub(r"\s*\+\s*", "+", normalized)
    tokens = re.findall(r"[#b]?[0-7][,'\.]*(?:\+[#b]?[0-7][,'\.]*)*|[-]+|\|", normalized)
    result = []
    for token in tokens:
        # 该谱面用数字下方的点表示低八度；编辑文本中统一写成逗号。
        result.append(token.replace(".", ","))
    return result


def group_measure_tokens(tokens, notes_per_measure):
    """按该谱面每小节的音符数插入小节线，异常长度留待人工整理。"""
    if "|" in tokens:
        return " ".join(tokens)
    if len(tokens) < notes_per_measure:
        return " ".join(tokens)
    groups = [tokens[index:index + notes_per_measure]
              for index in range(0, len(tokens), notes_per_measure)]
    return " | ".join(" ".join(group) for group in groups)


def read_score_image(image_path):
    """调用 RapidOCR 识别乐谱图片，返回文本及其坐标。"""
    try:
        from rapidocr import RapidOCR
    except ImportError:
        raise RuntimeError(
            "尚未安装图片识别依赖，请先运行：\n"
            "py -3 -m pip install -r tools/requirements-piano-ocr.txt"
        )
    try:
        result = RapidOCR()(image_path)
    except Exception as exc:
        raise RuntimeError("RapidOCR 图片识别失败：{}".format(exc))
    if result is None:
        raise RuntimeError("图片中没有识别到文字或数字，请尝试更清晰、裁剪过的图片。")
    texts = getattr(result, "txts", None)
    boxes = getattr(result, "boxes", None)
    if texts is not None and boxes is not None:
        words = []
        for text, box in zip(texts, boxes):
            points = list(box)
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            words.append({"text": str(text), "x": min(xs), "y": min(ys),
                          "width": max(xs) - min(xs), "height": max(ys) - min(ys)})
        if words:
            return words
    raise RuntimeError("图片中没有识别到文字或数字，请尝试更清晰、裁剪过的图片。")


def group_ocr_lines(words):
    """按 OCR 词框的纵坐标聚合文本行，保留横向顺序供人工核对。"""
    ordered = sorted(words, key=lambda word: (float(word.get("y", 0)), float(word.get("x", 0))))
    lines = []
    for word in ordered:
        y = float(word.get("y", 0))
        height = float(word.get("height", 12))
        center = y + height / 2
        target = next((line for line in reversed(lines)
                       if abs(line["center"] - center) <= max(8, height * 0.55)), None)
        if target is None:
            lines.append({"center": center, "items": [word]})
        else:
            target["items"].append(word)
            target["center"] = sum(float(item.get("y", 0)) + float(item.get("height", 12)) / 2
                                   for item in target["items"]) / len(target["items"])
    for line in lines:
        line["items"].sort(key=lambda word: float(word.get("x", 0)))
        line["text"] = " ".join(str(word.get("text", "")) for word in line["items"])
    return sorted(lines, key=lambda line: line["center"])


def launch_gui():
    """启动简谱转曲谱交互界面。"""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Piano SSVEP 简谱曲谱生成器")
    root.geometry("950x980")
    root.minsize(760, 760)

    root.columnconfigure(1, weight=1)
    root.rowconfigure(5, weight=1)
    root.rowconfigure(7, weight=1)
    root.rowconfigure(9, weight=2)
    title_var = tk.StringVar(value="未命名曲目")
    key_var = tk.StringVar(value="C")
    tempo_var = tk.StringVar(value="80")
    beats_var = tk.StringVar(value="4")
    output_var = tk.StringVar()

    ttk.Label(root, text="曲名").grid(row=0, column=0, padx=(14, 6), pady=10, sticky="w")
    ttk.Entry(root, textvariable=title_var, width=24).grid(row=0, column=1, padx=6, pady=10, sticky="ew")
    metadata = ttk.Frame(root)
    metadata.grid(row=1, column=0, columnspan=2, padx=10, sticky="ew")
    for col in (1, 3, 5):
        metadata.columnconfigure(col, weight=1)
    ttk.Label(metadata, text="大调调性").grid(row=0, column=0, padx=4, pady=5)
    ttk.Combobox(metadata, textvariable=key_var, values=(
        "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
    ), width=8).grid(row=0, column=1, padx=4, sticky="ew")
    ttk.Label(metadata, text="速度 BPM（四分音符）").grid(row=0, column=2, padx=4)
    ttk.Entry(metadata, textvariable=tempo_var, width=8).grid(row=0, column=3, padx=4, sticky="ew")
    ttk.Label(metadata, text="每小节拍数").grid(row=0, column=4, padx=4)
    ttk.Entry(metadata, textvariable=beats_var, width=8).grid(row=0, column=5, padx=4, sticky="ew")

    ttk.Label(root, text="和弦进程（| 分小节；同一小节多个和弦用空格分隔）").grid(
        row=2, column=0, columnspan=2, padx=14, pady=(12, 3), sticky="w")
    chords_box = tk.Text(root, height=3, wrap="word", undo=True)
    chords_box.grid(row=3, column=0, columnspan=2, padx=14, sticky="ew")

    ttk.Label(root, text="简谱（| 分小节；数字默认一拍；同拍多音用 +，例：1+3 5 | 6 6 5 -）").grid(
        row=4, column=0, columnspan=2, padx=14, pady=(12, 3), sticky="w")
    notation_box = tk.Text(root, height=8, wrap="word", undo=True)
    notation_box.grid(row=5, column=0, columnspan=2, padx=14, sticky="nsew")

    ttk.Label(root, text="第二声部简谱（默认每音半拍；低八度点写作逗号）").grid(
        row=6, column=0, columnspan=2, padx=14, pady=(8, 3), sticky="w")
    accompaniment_box = tk.Text(root, height=5, wrap="word", undo=True)
    accompaniment_box.grid(row=7, column=0, columnspan=2, padx=14, sticky="nsew")

    help_text = (
        "旋律默认每音一拍，伴奏默认每音半拍；同拍多音用 + 连接（如 1+3）；0 是休止，- 延长前音一拍；高/低八度用 ' / , 标记。"
        "和弦支持 C、Am、Cm7、F♯maj7、G/B、C major、C小七、C减七等写法；未知和弦会标为‘未知和弦’，仍播放谱面声部，能识别根音时以根音伴奏。"
        "和弦留空时尝试根据第二声部自动识别根音及常见和弦类型；请核对图片分小节结果。"
    )
    ttk.Label(root, text=help_text, wraplength=850, foreground="#555555").grid(
        row=8, column=0, columnspan=2, padx=14, pady=8, sticky="w")

    preview_frame = ttk.LabelFrame(root, text="生成预览")
    preview_frame.grid(row=9, column=0, columnspan=2, padx=14, pady=4, sticky="nsew")
    preview_frame.rowconfigure(0, weight=1)
    preview_frame.columnconfigure(0, weight=1)
    preview = tk.Text(preview_frame, height=8, wrap="none", state="disabled")
    preview.grid(row=0, column=0, sticky="nsew")
    preview_scroll = ttk.Scrollbar(preview_frame, orient="vertical", command=preview.yview)
    preview_scroll.grid(row=0, column=1, sticky="ns")
    preview.configure(yscrollcommand=preview_scroll.set)

    ttk.Label(root, text="输出文件").grid(row=10, column=0, padx=14, pady=8, sticky="w")
    output_row = ttk.Frame(root)
    output_row.grid(row=10, column=1, padx=(0, 14), pady=8, sticky="ew")
    output_row.columnconfigure(0, weight=1)
    ttk.Entry(output_row, textvariable=output_var).grid(row=0, column=0, sticky="ew")

    def browse_output():
        path = filedialog.asksaveasfilename(
            parent=root, title="保存可导入曲谱", defaultextension=".txt",
            initialfile="{}_piano.txt".format(title_var.get().strip() or "score"),
            filetypes=(("文本曲谱", "*.txt"), ("所有文件", "*.*")),
        )
        if path:
            output_var.set(path)

    ttk.Button(output_row, text="浏览…", command=browse_output).grid(row=0, column=1, padx=(6, 0))

    status_var = tk.StringVar(value="填写曲目信息和简谱，再点“生成导入文件”。")
    ttk.Label(root, textvariable=status_var).grid(row=11, column=0, columnspan=2, padx=14, pady=4, sticky="w")

    def get_score_content():
        title = title_var.get().strip() or "未命名曲目"
        key = key_var.get().strip()
        tempo = int(tempo_var.get().strip())
        beats = int(beats_var.get().strip())
        if tempo <= 0 or not 1 <= beats <= 12:
            raise ValueError("速度须为正数，每小节拍数须在 1 到 12 之间。")
        chord_text = chords_box.get("1.0", "end-1c").strip()
        accompaniment_text = accompaniment_box.get("1.0", "end-1c").strip()
        if not chord_text and not accompaniment_text:
            raise ValueError("请填写和弦进程或伴奏简谱。")
        melody = parse_jianpu(notation_box.get("1.0", "end-1c"), key=key, beats=beats)
        accompaniment = (parse_jianpu(
            accompaniment_text, key=key, beats=beats, default_duration=ACCOMPANIMENT_DEFAULT_DURATION
        ) if accompaniment_text else [])
        if chord_text:
            chord_groups = parse_chord_groups(chord_text)
            for group in chord_groups:
                for chord in group:
                    chord_midis_or_root(chord)
        else:
            try:
                inferred = infer_chords_from_accompaniment(accompaniment)
            except ValueError:
                inferred = ["未知和弦"] * len(melody)
            chord_groups = [[chord] for chord in inferred]
        if len(chord_groups) != len(melody):
            raise ValueError("和弦小节数（{}）与简谱小节数（{}）不同。".format(len(chord_groups), len(melody)))
        if accompaniment and len(accompaniment) != len(chord_groups):
            raise ValueError("伴奏小节数（{}）与和弦小节数（{}）不同。".format(
                len(accompaniment), len(chord_groups)))
        content = render_score(
            title, key, tempo, beats, chord_groups, melody, accompaniment_text
        )
        parse_score(content)  # 用导入端规则再检查一次生成结果。
        return content, chord_groups

    def generate():
        try:
            content, chord_groups = get_score_content()
            preview.configure(state="normal")
            preview.delete("1.0", "end")
            preview.insert("1.0", content)
            preview.configure(state="disabled")
            if not messagebox.askyesno(
                "人工确认曲谱",
                "请确认已对照图片检查和弦、音符、八度和节奏。\n\n"
                "确认后才会写出可导入文件（{} 小节、{} 个和弦）。".format(
                    len(chord_groups), sum(len(group) for group in chord_groups)),
                parent=root,
            ):
                status_var.set("已取消导出；可以继续修改识别结果。")
                return
            path = output_var.get().strip()
            if not path:
                path = filedialog.asksaveasfilename(
                    parent=root, title="保存可导入曲谱", defaultextension=".txt",
                    initialfile="{}_piano.txt".format(title_var.get().strip() or "score"),
                    filetypes=(("文本曲谱", "*.txt"), ("所有文件", "*.*")),
                )
                if not path:
                    return
                output_var.set(path)
            with open(path, "w", encoding="utf-8") as target:
                target.write(content)
            status_var.set("已生成 {}（{} 小节）。可在 piano_ssvep 中导入。".format(path, len(chord_groups)))
        except (OSError, UnicodeError, ValueError) as exc:
            messagebox.showerror("曲谱生成失败", str(exc), parent=root)
            status_var.set("请检查输入后重试。")

    def open_source():
        path = filedialog.askopenfilename(
            parent=root, title="打开简谱源文件",
            filetypes=(("简谱源文本", "*.txt"), ("所有文件", "*.*")),
        )
        if not path:
            return
        try:
            fields = read_builder_input(path)
            title_var.set(fields.get("TITLE", "未命名曲目"))
            key_var.set(fields.get("KEY", "C"))
            tempo_var.set(fields.get("TEMPO", "80"))
            beats_var.set(fields.get("BEATS", "4"))
            chords_box.delete("1.0", "end")
            chords_box.insert("1.0", fields.get("CHORDS", ""))
            notation_box.delete("1.0", "end")
            notation_box.insert("1.0", fields["JIANPU"])
            accompaniment_box.delete("1.0", "end")
            accompaniment_box.insert("1.0", fields.get("ACCOMPANIMENT", ""))
            status_var.set("已载入源文件：{}".format(path))
        except (OSError, UnicodeError, ValueError, KeyError) as exc:
            messagebox.showerror("无法打开源文件", str(exc), parent=root)

    def save_source():
        path = filedialog.asksaveasfilename(
            parent=root, title="保存简谱源文件", defaultextension=".txt",
            initialfile="{}_source.txt".format(title_var.get().strip() or "score"),
            filetypes=(("简谱源文本", "*.txt"), ("所有文件", "*.*")),
        )
        if not path:
            return
        source = _source_text(
            title_var.get().strip() or "未命名曲目", key_var.get().strip(),
            tempo_var.get().strip(), beats_var.get().strip(),
            chords_box.get("1.0", "end-1c"), notation_box.get("1.0", "end-1c"),
            accompaniment_box.get("1.0", "end-1c"),
        )
        try:
            with open(path, "w", encoding="utf-8") as target:
                target.write(source)
            status_var.set("源文件已保存：{}".format(path))
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=root)

    def recognize_image():
        image_path = filedialog.askopenfilename(
            parent=root, title="选择乐谱图片",
            filetypes=(("乐谱图片", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("所有文件", "*.*")),
        )
        if not image_path:
            return
        key_var.set("C")
        beats_var.set("4")
        tempo_var.set("80")
        status_var.set("正在识别图片中的文字和数字…")
        root.update_idletasks()
        try:
            words = read_score_image(image_path)
            lines = group_ocr_lines(words)
            if not lines:
                raise ValueError("图片中没有识别到文字或数字。请尝试更清晰、裁剪过的图片。")

            number_lines = []
            for line in lines:
                selected = extract_jianpu_tokens(line["text"])
                if len(selected) >= 4:
                    number_lines.append((line["center"], " ".join(selected)))

            all_text = "\n".join(line["text"] for line in lines)
            header_bottom = min((y for y, _ in number_lines), default=float("inf"))
            header_text = " ".join(
                line["text"] for line in lines if line["center"] < header_bottom
            )
            key_match = re.search(r"1\s*=\s*([A-G])", all_text, re.IGNORECASE)
            meter_match = re.search(r"([1-9][0-9]?)\s*/\s*4", all_text)
            if key_match:
                key_var.set(key_match.group(1).upper())
            if meter_match:
                beats_var.set(meter_match.group(1))
            else:
                stacked_meter = re.search(r"\b([2-9])\b\D{0,4}\b4\b", header_text)
                if stacked_meter:
                    beats_var.set(stacked_meter.group(1))

            # 页眉中的调性 C 容易被 OCR 当作和弦；和弦以伴奏音符推断或人工输入为准。
            chords_box.delete("1.0", "end")

            # 按上下相邻两条数字行作为独立声部；两个声部在同一小节起点同步播放。
            melody_rows = []
            accompaniment_rows = []
            for pair_start in range(0, len(number_lines) - 1, 2):
                first = extract_jianpu_tokens(number_lines[pair_start][1])
                second = extract_jianpu_tokens(number_lines[pair_start + 1][1])
                if len(first) <= len(second):
                    melody_tokens, accompaniment_tokens = first, second
                else:
                    melody_tokens, accompaniment_tokens = second, first
                detected_beats = int(beats_var.get())
                melody_rows.append(group_measure_tokens(melody_tokens, detected_beats))
                accompaniment_rows.append(group_measure_tokens(
                    accompaniment_tokens, detected_beats * 2
                ))
            if melody_rows:
                notation_box.delete("1.0", "end")
                notation_box.insert("1.0", " | ".join(melody_rows))
            if accompaniment_rows:
                accompaniment_box.delete("1.0", "end")
                accompaniment_box.insert("1.0", " | ".join(accompaniment_rows))
            if accompaniment_rows:
                try:
                    accompaniment_measures = parse_jianpu(
                        " | ".join(accompaniment_rows), key=key_var.get(),
                        beats=int(beats_var.get()),
                        default_duration=ACCOMPANIMENT_DEFAULT_DURATION,
                    )
                    inferred = infer_chords_from_accompaniment(accompaniment_measures)
                    chords_box.delete("1.0", "end")
                    chords_box.insert("1.0", " | ".join(inferred))
                except (ValueError, TypeError):
                    chords_box.delete("1.0", "end")

            review = tk.Toplevel(root)
            review.title("图片识别结果 — 请人工核对")
            review.geometry("780x650")
            review.transient(root)
            review.columnconfigure(0, weight=1)
            review.rowconfigure(3, weight=1)
            ttk.Label(
                review,
                text="图片：{}\n已按拍号尝试分小节；上下两行分别作为声部并同步播放。请核对声部、音符、八度点、小节线和拍号。图片未标速度，当前按 {} BPM 处理。".format(
                    os.path.basename(image_path), tempo_var.get()),
                wraplength=740,
            ).grid(row=0, column=0, padx=12, pady=10, sticky="w")
            chord_text = "和弦候选：" + chords_box.get("1.0", "end-1c").strip()
            ttk.Label(review, text=chord_text, wraplength=740).grid(
                row=1, column=0, padx=12, pady=4, sticky="w")
            ttk.Label(review, text="数字行候选（可选择并覆盖旋律或伴奏声部）").grid(
                row=2, column=0, padx=12, pady=(8, 3), sticky="w")
            candidate_box = tk.Listbox(review, selectmode="extended", exportselection=False)
            candidate_box.grid(row=3, column=0, padx=12, pady=4, sticky="nsew")
            for row_index, (y, text) in enumerate(number_lines, 1):
                candidate_box.insert("end", "第 {} 行（y≈{}）：{}".format(row_index, int(y), text))
            all_text = "\n".join(line["text"] for line in lines)
            raw_box = tk.Text(review, height=8, wrap="word")
            raw_box.grid(row=4, column=0, padx=12, pady=6, sticky="ew")
            raw_box.insert("1.0", all_text or "（无文字结果）")
            raw_box.configure(state="disabled")

            def append_selected(target_box, notes_per_measure):
                selected = candidate_box.curselection()
                if not selected:
                    messagebox.showinfo("选择数字行", "请先选择一行或多行数字候选。", parent=review)
                    return
                extracted = " | ".join(
                    group_measure_tokens(
                        extract_jianpu_tokens(number_lines[index][1]), notes_per_measure
                    ) for index in selected
                )
                target_box.delete("1.0", "end")
                target_box.insert("1.0", extracted)
                status_var.set("已替换所选声部；请核对小节线和八度点。")

            def open_original_image():
                try:
                    if hasattr(os, "startfile"):
                        os.startfile(image_path)
                    else:
                        messagebox.showinfo("原图路径", image_path, parent=review)
                except OSError as exc:
                    messagebox.showerror("无法打开原图", str(exc), parent=review)

            button_row = ttk.Frame(review)
            button_row.grid(row=5, column=0, padx=12, pady=10, sticky="e")
            ttk.Button(button_row, text="打开原图核对", command=open_original_image).pack(side="left", padx=4)
            ttk.Button(button_row, text="所选行作为旋律", command=lambda: append_selected(
                notation_box, int(beats_var.get())
            )).pack(side="left", padx=4)
            ttk.Button(button_row, text="所选行作为第二声部", command=lambda: append_selected(
                accompaniment_box, int(beats_var.get()) * 2
            )).pack(side="left", padx=4)
            ttk.Button(button_row, text="关闭", command=review.destroy).pack(side="left", padx=4)
            status_var.set("识别完成，检测到 {} 行数字候选；请核对声部、小节分组和和弦。".format(
                len(number_lines)))
        except (OSError, RuntimeError, ValueError) as exc:
            status_var.set("图片识别失败。")
            messagebox.showerror("图片识别失败", str(exc), parent=root)

    actions = ttk.Frame(root)
    actions.grid(row=12, column=0, columnspan=2, padx=14, pady=(5, 14), sticky="e")
    ttk.Button(actions, text="识别乐谱图片…", command=recognize_image).pack(side="left", padx=4)
    ttk.Button(actions, text="打开源文件…", command=open_source).pack(side="left", padx=4)
    ttk.Button(actions, text="保存源文件…", command=save_source).pack(side="left", padx=4)
    ttk.Button(actions, text="生成导入文件", command=generate).pack(side="left", padx=4)

    root.mainloop()
    return 0


def main():
    parser = argparse.ArgumentParser(description="根据简谱文本生成钢琴程序曲谱 TXT")
    parser.add_argument("input", nargs="?", help="简谱源文本文件，UTF-8 编码")
    parser.add_argument("-o", "--output", help="输出曲谱 TXT；默认在输入文件旁生成 *_piano.txt")
    parser.add_argument("--template", metavar="PATH", help="写出简谱源文件模板后退出")
    args = parser.parse_args()
    if not args.input and not args.template:
        try:
            return launch_gui()
        except ImportError as exc:
            print("无法启动图形界面：{}".format(exc), file=sys.stderr)
            return 2
    try:
        if args.template:
            with open(args.template, "w", encoding="utf-8") as target:
                target.write(TEMPLATE)
            print("已生成模板：{}".format(os.path.abspath(args.template)))
            return 0
        if not args.input:
            parser.error("请提供输入文件，或使用 --template PATH 创建模板")
        fields = read_builder_input(args.input)
        key = fields.get("KEY", "C")
        tempo = int(fields.get("TEMPO", "80"))
        beats = int(fields.get("BEATS", "4"))
        melody = parse_jianpu(fields["JIANPU"], key=key, beats=beats)
        accompaniment_text = fields.get("ACCOMPANIMENT", "").strip()
        accompaniment = (parse_jianpu(
            accompaniment_text, key=key, beats=beats, default_duration=ACCOMPANIMENT_DEFAULT_DURATION
        ) if accompaniment_text else [])
        chord_text = fields.get("CHORDS", "").strip()
        if chord_text:
            chord_groups = parse_chord_groups(chord_text)
        else:
            try:
                inferred = infer_chords_from_accompaniment(accompaniment)
            except ValueError:
                inferred = ["未知和弦"] * len(melody)
            chord_groups = [[chord] for chord in inferred]
        if len(chord_groups) != len(melody):
            raise ValueError("和弦小节数（{}）与简谱小节数（{}）不同".format(len(chord_groups), len(melody)))
        if accompaniment and len(accompaniment) != len(chord_groups):
            raise ValueError("伴奏小节数（{}）与和弦小节数（{}）不同".format(
                len(accompaniment), len(chord_groups)))
        for group in chord_groups:
            for chord in group:
                chord_midis_or_root(chord)
        content = render_score(
            fields.get("TITLE", "未命名曲目"), key, tempo, beats,
            chord_groups, melody, accompaniment_text,
        )
        output = args.output or os.path.splitext(args.input)[0] + "_piano.txt"
        with open(output, "w", encoding="utf-8") as target:
            target.write(content)
        print("已生成：{}（{} 小节）".format(os.path.abspath(output), len(chord_groups)))
        return 0
    except (OSError, UnicodeError, ValueError) as exc:
        print("曲谱生成失败：{}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
