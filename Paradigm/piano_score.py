# -*- coding: utf-8 -*-
"""钢琴曲谱文件解析及常见和弦音高转换。"""

import re
import unicodedata


ROOT_MIDI = {"C": 48, "D": 50, "E": 52, "F": 53, "G": 55, "A": 57, "B": 59}
ROOT_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCOMPANIMENT_DEFAULT_DURATION = 0.5
CHORD_INTERVALS = {
    "": (0, 4, 7), "maj": (0, 4, 7), "M": (0, 4, 7),
    "m": (0, 3, 7), "min": (0, 3, 7), "-": (0, 3, 7), "5": (0, 7),
    "dim": (0, 3, 6), "aug": (0, 4, 8), "+": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11), "M7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10), "min7": (0, 3, 7, 10),
    "mmaj7": (0, 3, 7, 11), "minmaj7": (0, 3, 7, 11),
    "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10), "m7#5": (0, 3, 8, 10),
    "ø": (0, 3, 6, 10), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 14), "6/9": (0, 4, 7, 9, 14),
    "maj9": (0, 4, 7, 11, 14),
    "M9": (0, 4, 7, 11, 14), "m9": (0, 3, 7, 10, 14),
    "add9": (0, 4, 7, 14), "madd9": (0, 3, 7, 14), "add11": (0, 4, 7, 17),
    "7sus4": (0, 5, 7, 10), "7b5": (0, 4, 6, 10), "7#5": (0, 4, 8, 10),
    "11": (0, 4, 7, 10, 14, 17), "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21), "7b9": (0, 4, 7, 10, 13),
    "7#9": (0, 4, 7, 10, 15), "maj7#11": (0, 4, 7, 11, 18),
}


def chord_midis(symbol):
    """解析英文、符号和中文和弦记法，返回 C3 附近的 MIDI 音。"""
    symbol = unicodedata.normalize("NFKC", str(symbol).strip())
    symbol = (symbol.replace("♯", "#").replace("♭", "b")
              .replace("／", "/").replace("−", "-").replace("–", "-"))
    symbol = re.sub(r"\s*/\s*", "/", symbol)
    match = re.fullmatch(r"([A-Ga-g])([#b]?)(.*?)(?:/([A-Ga-g][#b]?))?", symbol)
    if not match:
        raise ValueError("无法识别和弦：{}".format(symbol))
    letter, accidental, quality, bass = match.groups()
    letter = letter.upper()
    if bass:
        bass = bass[0].upper() + bass[1:]
    original_quality = re.sub(r"\s+", "", quality)
    # 大写 M 与小写 m 是不同和弦，先保留这一常用大小写区别。
    if original_quality in ("M", "M7", "M9"):
        quality = {"M": "", "M7": "maj7", "M9": "maj9"}[original_quality]
    else:
        quality = original_quality.casefold()
    aliases = {
        "major": "", "maj": "", "大": "", "大三": "", "大三和弦": "",
        "minor": "m", "min": "m", "小": "m", "小三": "m", "小三和弦": "m",
        "-7": "m7", "minor7": "m7", "min7": "m7",
        "major7": "maj7", "大七": "maj7", "大七和弦": "maj7",
        "小七": "m7", "小七和弦": "m7", "dominant7": "7",
        "属七": "7", "属七和弦": "7", "diminished": "dim",
        "减": "dim", "减三": "dim", "减和弦": "dim",
        "diminished7": "dim7", "减七": "dim7", "减七和弦": "dim7",
        "augmented": "aug", "增": "aug", "增三": "aug", "增和弦": "aug",
        "挂二": "sus2", "挂四": "sus4", "△7": "maj7", "△9": "maj9",
        "ø7": "m7b5", "o": "dim", "o7": "dim7", "°": "dim", "°7": "dim7",
        "7sus": "7sus4",
    }
    quality = aliases.get(quality, quality)
    if quality not in CHORD_INTERVALS:
        raise ValueError("暂不支持和弦类型：{}（{}）".format(quality or "大三和弦", symbol))
    root = ROOT_MIDI[letter] + (1 if accidental == "#" else -1 if accidental == "b" else 0)
    tones = [root + interval for interval in CHORD_INTERVALS[quality]]
    if bass:
        bass_note = ROOT_MIDI[bass[0]] + (1 if bass.endswith("#") else -1 if bass.endswith("b") else 0)
        tones.insert(0, bass_note - 12 if bass_note >= root else bass_note)
    if any(not 24 <= note <= 96 for note in tones):
        raise ValueError("和弦音超出当前音源范围（MIDI 24–96）：{}".format(symbol))
    return tuple(tones)


def chord_midis_or_root(symbol):
    """未知和弦至少尝试弹根音；无法识别根音时返回空音集。"""
    try:
        return chord_midis(symbol)
    except ValueError:
        normalized = unicodedata.normalize("NFKC", str(symbol).strip())
        normalized = normalized.replace("♯", "#").replace("♭", "b")
        match = re.match(r"^([A-Ga-g])([#b]?)", normalized)
        if not match:
            return ()
        letter, accidental = match.groups()
        root = ROOT_MIDI[letter.upper()]
        root += 1 if accidental == "#" else -1 if accidental == "b" else 0
        return (root,) if 24 <= root <= 96 else ()


def chord_display_label(symbol):
    """和弦类型不支持时，在曲谱上明确显示未知和弦。"""
    try:
        chord_midis(symbol)
    except ValueError:
        return "未知和弦"
    return symbol


def _sections(text):
    result = {}
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("第 {} 行应为 KEY=VALUE 格式".format(line_no))
        key, value = line.split("=", 1)
        key = key.strip().upper()
        if key in result:
            raise ValueError("字段重复：{}".format(key))
        result[key] = value.strip()
    return result


def parse_chord_groups(text):
    """解析按小节分组的和弦；同一组多个和弦在该小节内均分时长。"""
    text = unicodedata.normalize("NFKC", text).replace("，", ",")
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\|{2,}", "|", text)
    # 允许 C major、Am 7 等常见空格写法，同时保留空格分隔和弦的行为。
    text = re.sub(
        r"([A-Ga-g][#b]?)[ \t]+(major|minor|maj|min|dim|aug|sus2|sus4|m7|M7|m|M|7|大三和弦|小三和弦|大七和弦|小七和弦)(?:[ \t]*(7|9))?",
        lambda match: "{}{}{}".format(
            match.group(1), match.group(2), match.group(3) or ""
        ), text,
        flags=re.IGNORECASE,
    )
    if "|" in text:
        groups = [[token for token in re.split(r"[\s,;]+", part.strip()) if token]
                  for part in text.split("|")]
        if any(not group for group in groups):
            raise ValueError("CHORDS 中存在空小节；每个 | 两侧都要有和弦")
        return groups
    return [[token] for token in re.split(r"[\s,;]+", text.strip()) if token]


def parse_score(text):
    """解析 piano_ssvep 文本格式，返回逐小节和弦、旋律及节拍参数。"""
    if "=" not in text:
        # 兼容旧版仅含和弦序列的 TXT/CSV 文件。
        # 保留大小写：Am 与 AM 含义不同，后者按大写 M 作为大三和弦兼容处理。
        chords = [x for x in re.split(r"[\s,;|]+", text) if x]
        if not chords:
            raise ValueError("曲谱文件为空")
        measures = [[chord] for chord in chords]
        return {"title": "未命名曲目", "tempo": 80, "beats": 4,
                "chords": chords, "measures": measures, "melody": [],
                "accompaniment": []}
    fields = _sections(text)
    title = fields.get("TITLE", "未命名曲目")
    tempo = int(fields.get("TEMPO", "80"))
    beats = int(fields.get("BEATS", "4"))
    if tempo <= 0 or not 1 <= beats <= 12:
        raise ValueError("TEMPO 必须为正数，BEATS 需在 1 到 12 之间")
    accompaniment_text = fields.get("ACCOMPANIMENT", "").strip()
    accompaniment = (parse_jianpu(
        accompaniment_text, key=fields.get("KEY", "C"), beats=beats,
        default_duration=ACCOMPANIMENT_DEFAULT_DURATION,
    ) if accompaniment_text else [])
    chord_text = fields.get("CHORDS", "").strip()
    if chord_text:
        measures = parse_chord_groups(chord_text)
        chords = []
        for measure in measures:
            for chord in measure:
                chords.append(chord)
    elif accompaniment:
        try:
            chords = infer_chords_from_accompaniment(accompaniment)
        except ValueError:
            chords = ["未知和弦"] * len(accompaniment)
        measures = [[chord] for chord in chords]
    else:
        raise ValueError("请提供 CHORDS 和弦进程，或提供可推断和弦的 ACCOMPANIMENT")
    if accompaniment and len(accompaniment) != len(measures):
        raise ValueError("伴奏小节数（{}）与和弦小节数（{}）不同".format(
            len(accompaniment), len(measures)))
    melody_text = fields.get("MELODY", "")
    melody_measures = []
    if melody_text:
        for measure in melody_text.split("|"):
            events = []
            for token in measure.split():
                match = re.fullmatch(r"(R|[A-G][#b]?\d(?:\+[A-G][#b]?\d)*)(?::(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?))?", token, re.I)
                if not match:
                    raise ValueError("旋律音符格式错误：{}".format(token))
                notes, length = match.groups()
                beats_len = _parse_length(length or "1")
                if notes.upper() == "R":
                    midi = None
                else:
                    midi_notes = tuple(_note_midi(note.upper()) for note in notes.split("+"))
                    if any(not 24 <= note <= 96 for note in midi_notes):
                        raise ValueError("旋律音域超出当前音源范围（MIDI 24–96）：{}".format(notes))
                    midi = midi_notes[0] if len(midi_notes) == 1 else midi_notes
                events.append((midi, beats_len))
            if not events:
                raise ValueError("旋律中存在空小节")
            melody_measures.append(events)
        if len(melody_measures) != len(measures):
            raise ValueError("旋律小节数（{}）必须与和弦小节数（{}）相同".format(len(melody_measures), len(measures)))
        for index, events in enumerate(melody_measures, 1):
            if abs(sum(length for _, length in events) - beats) > 1e-6:
                raise ValueError("第 {} 小节旋律时值总和须等于 BEATS={}".format(index, beats))
    return {"title": title, "tempo": tempo, "beats": beats, "chords": chords,
            "measures": measures, "melody": melody_measures,
            "accompaniment": accompaniment}


def _parse_length(value):
    try:
        numerator, denominator = (value.split("/", 1) + ["1"])[:2] if "/" in value else (value, "1")
        length = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        raise ValueError("音符时值无效：{}".format(value))
    if length <= 0:
        raise ValueError("音符时值必须大于零")
    return length


def _note_midi(note):
    match = re.fullmatch(r"([A-G])([#b]?)(\d)", note)
    letter, accidental, octave = match.groups()
    return (int(octave) + 1) * 12 + ROOT_SEMITONES[letter] + (1 if accidental == "#" else -1 if accidental == "b" else 0)


def parse_jianpu(text, key="C", beats=4, default_duration=1.0):
    """把简谱数字转换为音名事件；1拍一音，:n 指定拍数，0 为休止，- 延长前音。"""
    # 兼容 OCR 和输入法可能产生的全角、上标加号。
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"＋": "+", "﹢": "+", "⁺": "+"}))
    text = "".join(
        "," if unicodedata.name(char, "").endswith("DOT BELOW") else char
        for char in text
        if not (unicodedata.combining(char) and
                not unicodedata.name(char, "").endswith("DOT BELOW"))
        and unicodedata.category(char) != "Cf"
    )
    text = re.sub(r"\s*\+\s*", "+", text)
    key_match = re.fullmatch(r"([A-Ga-g])([#bB]?)", key.strip())
    if not key_match:
        raise ValueError("KEY 请使用 C、D、Eb 等大调调性")
    root_letter, accidental = key_match.groups()
    root_letter = root_letter.upper()
    accidental = accidental.lower()
    tonic = ROOT_SEMITONES[root_letter] + (1 if accidental == "#" else -1 if accidental == "b" else 0)
    scale = (0, 2, 4, 5, 7, 9, 11)
    measures = []
    for measure_index, raw_measure in enumerate(text.replace("\n", "|").split("|"), 1):
        tokens = raw_measure.split()
        if not tokens:
            continue
        events = []
        for token in tokens:
            if token.startswith("-"):
                amount = _parse_length(token[1:] or str(default_duration))
                if not events or events[-1][0] is None:
                    raise ValueError("第 {} 小节延音符前须有音符".format(measure_index))
                previous = events[-1]
                events[-1] = (previous[0], previous[1] + amount)
                continue
            match = re.fullmatch(r"(.+?)(?::(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?))?", token)
            if not match:
                raise ValueError("无法识别简谱音符：{}".format(token))
            note_text, length = match.groups()
            duration = _parse_length(length or str(default_duration))
            midi_notes = []
            note_tokens = [part.strip() for part in re.split(r"[+＋﹢⁺]", note_text)]
            for note_token in note_tokens:
                note_match = re.fullmatch(r"([#b]?)([0-7])([',.]*)", note_token)
                if not note_match:
                    raise ValueError("无法识别简谱音符：{}（组合中的音符“{}”格式错误）".format(
                        token, note_token
                    ))
                accidental_note, digit, octave_marks = note_match.groups()
                if digit == "0":
                    if len(note_tokens) != 1 or accidental_note or octave_marks:
                        raise ValueError("休止符 0 不可与其他音符组合，也不可带升降号或八度点")
                    midi_notes.append(None)
                    continue
                semitone = tonic + scale[int(digit) - 1]
                semitone += 1 if accidental_note == "#" else -1 if accidental_note == "b" else 0
                octave_shift = octave_marks.count("'") - sum(
                    octave_marks.count(mark) for mark in (",", ".")
                )
                midi_notes.append(60 + semitone + 12 * octave_shift)
            midi = midi_notes[0] if len(midi_notes) == 1 else tuple(midi_notes)
            events.append((midi, duration))
        if abs(sum(length for _, length in events) - beats) > 1e-6:
            raise ValueError("第 {} 小节时值合计为 {} 拍，须等于 {} 拍".format(
                measure_index, sum(length for _, length in events), beats))
        measures.append(events)
    if not measures:
        raise ValueError("没有读到简谱小节")
    return measures


def infer_chords_from_accompaniment(measures):
    """根据每小节伴奏音高识别根音及常见和弦类型。"""
    root_names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    qualities = ("", "m", "7", "maj7", "m7", "dim", "dim7", "m7b5",
                 "aug", "sus2", "sus4", "6", "m6", "9", "m9", "add9", "7sus4")
    chords = []
    for measure_index, events in enumerate(measures, 1):
        notes = [
            note
            for midi, _ in events
            for note in (midi if isinstance(midi, (tuple, list)) else (midi,))
            if note is not None
        ]
        pitch_classes = frozenset(note % 12 for note in notes)
        if len(pitch_classes) < 3:
            raise ValueError(
                "第 {} 小节有效伴奏音高不足三个，无法自动识别和弦".format(measure_index)
            )
        candidates = []
        for root_index, root_name in enumerate(root_names):
            for quality in qualities:
                intervals = CHORD_INTERVALS[quality]
                chord_pitches = frozenset((root_index + interval) % 12 for interval in intervals)
                missing = len(chord_pitches - pitch_classes)
                extra = len(pitch_classes - chord_pitches)
                # 允许伴奏中混入一个非和弦音，或漏掉一个和弦音。
                if missing + extra <= 1:
                    symbol = root_name + quality
                    candidates.append((missing + extra, missing, symbol, root_index))
        if not candidates:
            raise ValueError("第 {} 小节伴奏音高无法匹配常见和弦".format(measure_index))
        best_score = min((mismatch, missing) for mismatch, missing, _, _ in candidates)
        best = sorted({symbol for mismatch, missing, symbol, _ in candidates
                       if (mismatch, missing) == best_score})
        if len(best) > 1 and notes:
            # C6 与 Am7 等和弦可能共用同一组音级，用最低音辅助判断根音。
            bass_pitch = min(notes) % 12
            bass_roots = [symbol for mismatch, missing, symbol, root_index in candidates
                          if (mismatch, missing) == best_score and symbol in best
                          and root_index == bass_pitch]
            if len(bass_roots) == 1:
                best = bass_roots
        if len(best) != 1:
            raise ValueError(
                "第 {} 小节伴奏音高对应多个和弦（{}），请检查伴奏或手动填写 CHORDS".format(
                    measure_index, "、".join(best)
                )
            )
        chords.append(best[0])
    return chords


def render_score(title, key, tempo, beats, chords, melody, accompaniment_text=""):
    """生成可供 piano_ssvep.py 导入的 UTF-8 文本。"""
    if len(chords) != len(melody):
        raise ValueError("和弦数与旋律小节数必须相同")
    chord_line = " | ".join(" ".join(measure) for measure in chords)
    melody_bars = []
    for events in melody:
        tokens = []
        for midi, duration in events:
            if midi is None:
                name = "R"
            else:
                names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
                midi_notes = midi if isinstance(midi, (tuple, list)) else (midi,)
                name = "+".join(
                    names[note % 12] + str(note // 12 - 1) for note in midi_notes
                )
            amount = int(duration) if float(duration).is_integer() else str(duration)
            tokens.append("{}:{}".format(name, amount))
        melody_bars.append(" ".join(tokens))
    accompaniment_line = accompaniment_text.strip().replace("\n", " | ")
    output = "TITLE={}\nKEY={}\nTEMPO={}\nBEATS={}\nCHORDS={}\nMELODY={}\n".format(
        title, key, tempo, beats, chord_line, " | ".join(melody_bars))
    if accompaniment_line:
        output += "ACCOMPANIMENT={}\n".format(accompaniment_line)
    return output
