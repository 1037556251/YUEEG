# -*- coding: utf-8 -*-
"""七键钢琴布局的 C/F/G 和弦 SSVEP 刺激界面。

运行：python piano_ssvep.py
依赖：pygame（python -m pip install pygame）

频率及目标刷新率在文件顶部配置。程序使用 pygame 的单调运行时钟按
绝对时间计算每个键的相位，不依靠逐帧累加或 sleep；实际可呈现的闪烁
精度仍受显示器刷新率、垂直同步和操作系统调度限制。
"""

import sys
import ctypes
import math
import array
import re
import os

import pygame

try:
    # 在项目中运行时从共享配置读取参数；复制到其他目录后则使用下方默认值。
    from config import (
        PIANO_ACCOMPANIMENT_GAIN as ACCOMPANIMENT_GAIN,
        PIANO_MELODY_ENABLED as DEFAULT_MELODY_ENABLED,
        PIANO_CHORD_PROGRESSION as DEFAULT_CHORD_PROGRESSION,
        PIANO_DISPLAY_REFRESH_RATE_HZ as DISPLAY_REFRESH_RATE_HZ,
        PIANO_MELODY_GAIN as MELODY_GAIN,
        PIANO_MELODY_MEASURES as DEFAULT_MELODY_MEASURES,
        PIANO_SSVEP_TARGET_FREQUENCIES_HZ as TARGET_FREQUENCIES_HZ,
    )
except ImportError:
    TARGET_FREQUENCIES_HZ = (6.0, 6.67, 7.5, 8.57, 9.0, 10.0, 11.0)
    DISPLAY_REFRESH_RATE_HZ = 60
    DEFAULT_MELODY_ENABLED = True
    ACCOMPANIMENT_GAIN = 0.45
    MELODY_GAIN = 1.40
    DEFAULT_CHORD_PROGRESSION = ("C", "F", "C", "F", "C", "G", "C", "C", "F", "C", "G", "C")
    DEFAULT_MELODY_MEASURES = (
        ("C4", "C4", "G4", "G4"), ("A4", "A4", "G4", None),
        ("F4", "F4", "E4", "E4"), ("D4", "D4", "C4", None),
        ("G4", "G4", "F4", "F4"), ("E4", "E4", "D4", None),
        ("G4", "G4", "F4", "F4"), ("E4", "E4", "D4", None),
        ("C4", "C4", "G4", "G4"), ("A4", "A4", "G4", None),
        ("F4", "F4", "E4", "E4"), ("D4", "D4", "C4", None),
    )


# --------------------------- 可调整的显示参数 ---------------------------
NOTE_NAMES = ("C4", "D4", "E4", "F4", "G4", "A4", "B4")
CHORD_TARGET_LABELS = ("C", "F", "G")  # 前三个白键显示的和弦类别
KEY_BINDINGS = (pygame.K_c, pygame.K_f, pygame.K_g)
KEY_INDEX_BY_CODE = {key_code: index for index, key_code in enumerate(KEY_BINDINGS)}
KEY_INDEX_BY_CHAR = {label.lower(): index for index, label in enumerate(CHORD_TARGET_LABELS)}
# SDL2 USB 键盘扫描码：A=4、B=5、C=6、D=7、E=8、F=9、G=10。
# 使用固定 SDL 扫描码，兼容 Pygame 2.6.1（无需调用较新版本才有的转换接口）。
KEY_INDEX_BY_SCANCODE = {6: 0, 9: 1, 10: 2}
WINDOWS_VIRTUAL_KEYS = tuple(ord(label) for label in CHORD_TARGET_LABELS)
FULLSCREEN = False                # False 使用窗口模式；True 可切换为全屏
MAXIMIZE_ON_START = True           # 窗口模式下启动后默认最大化
WINDOW_SIZE = (2560, 1440)        # 窗口模式的初始大小
FPS = DISPLAY_REFRESH_RATE_HZ     # 建议设为显示器实际刷新率：60 或 120
WHITE_KEY_HEIGHT_RATIO = 0.56    # 白键占屏幕高度比例，顶部空间用于曲谱
BLACK_KEY_WIDTH_RATIO = 0.60      # 黑键宽度 / 白键宽度
BLACK_KEY_HEIGHT_RATIO = 0.60     # 黑键高度 / 白键高度
LIGHT_COLOR = (245, 245, 245)     # 闪烁亮相
DARK_COLOR = (75, 75, 75)         # 闪烁暗相
BLACK_COLOR = (0, 0, 0)           # 装饰黑键保持纯黑
LABEL_COLOR = (20, 20, 20)
SELECTED_BORDER_COLOR = (40, 130, 230)
SCORE_TEXT_COLOR = (245, 245, 245)
SCORE_WRONG_COLOR = (240, 70, 70)
SCORE_CORRECT_COLOR = (70, 220, 120)
SCORE_ACTIVE_BORDER = (255, 205, 55)
SCORE_BG_COLOR = (30, 30, 30)
IMPORT_BUTTON_COLOR = (65, 85, 115)

# 《小星星》伴奏和弦进程；每个和弦类别对应一个小节。
DEFAULT_SCORE_NAME = "小星星"
DEFAULT_SCORE = DEFAULT_CHORD_PROGRESSION
NOTE_TO_MIDI = {"C4": 60, "D4": 62, "E4": 64, "F4": 65, "G4": 67, "A4": 69, "B4": 71}
AUDIO_SAMPLE_RATE = 22050
AUDIO_DURATION_SECONDS = 3.0       # 每小节伴奏总时长，4/4 拍对应约 80 BPM
BEATS_PER_MEASURE = 4
SUBDIVISIONS_PER_BEAT = 2          # 八分音符
CHORD_ROOT_MIDI = {"C": 48, "F": 53, "G": 55}  # C3、F3、G3
ARPEGGIO_STEPS_PER_MEASURE = BEATS_PER_MEASURE * SUBDIVISIONS_PER_BEAT
ARPEGGIO_STEP_SECONDS = AUDIO_DURATION_SECONDS / ARPEGGIO_STEPS_PER_MEASURE
ARPEGGIO_NOTE_SECONDS = ARPEGGIO_STEP_SECONDS * 0.92
MELODY_BEAT_SECONDS = AUDIO_DURATION_SECONDS / BEATS_PER_MEASURE
MELODY_NOTE_SECONDS = MELODY_BEAT_SECONDS * 0.92


class PianoKey:
    """一个会按自身频率闪烁的白键。"""

    def __init__(self, note, frequency_hz, rect, index):
        self.note = note
        self.frequency_hz = float(frequency_hz)
        self.rect = pygame.Rect(rect)
        self.index = index

    def is_bright(self, elapsed_seconds):
        """以 50% 占空比计算方波亮暗相位。"""
        phase = (elapsed_seconds * self.frequency_hz) % 1.0
        return phase < 0.5

    def draw(self, surface, elapsed_seconds, font, selected=False):
        is_chord_target = self.index < len(CHORD_TARGET_LABELS)
        if is_chord_target:
            color = LIGHT_COLOR if self.is_bright(elapsed_seconds) else DARK_COLOR
        else:
            # 后四个白键保留键面，但作为非目标键保持静止且不显示标签。
            color = LIGHT_COLOR
        pygame.draw.rect(surface, color, self.rect)
        pygame.draw.rect(surface, (25, 25, 25), self.rect, width=2)

        if is_chord_target:
            # 和弦类别取代音名/频率文字，仅在三个闪烁目标上显示。
            label = font.render(CHORD_TARGET_LABELS[self.index], True, LABEL_COLOR)
            label_y = self.rect.y + int(self.rect.height * 0.72)
            surface.blit(label, label.get_rect(center=(self.rect.centerx, label_y)))

        if selected:
            pygame.draw.rect(surface, SELECTED_BORDER_COLOR, self.rect, width=5)


class SSVEP_Piano:
    """钢琴布局 SSVEP 界面及主事件循环。"""

    def __init__(self):
        if len(TARGET_FREQUENCIES_HZ) != len(NOTE_NAMES):
            raise ValueError("必须为 C4 至 B4 配置恰好 7 个目标频率。")
        if any(float(frequency) <= 0 for frequency in TARGET_FREQUENCIES_HZ):
            raise ValueError("目标频率必须为正数。")

        pygame.mixer.pre_init(AUDIO_SAMPLE_RATE, -16, 1, 512)
        pygame.init()
        pygame.display.set_caption("SSVEP 钢琴键盘")
        flags = pygame.FULLSCREEN if FULLSCREEN else pygame.RESIZABLE
        if FULLSCREEN:
            self.screen = pygame.display.set_mode((0, 0), flags | pygame.DOUBLEBUF)
        else:
            self.screen = pygame.display.set_mode(WINDOW_SIZE, flags | pygame.DOUBLEBUF)
            if MAXIMIZE_ON_START:
                self._maximize_window()
        self.width, self.height = self.screen.get_size()
        self.clock = pygame.time.Clock()
        # 中文曲谱标签优先使用系统中文字体。
        self.font_size = max(18, int(self.height * 0.035))
        self.font = self._make_font(self.font_size)
        self.score_title_font = self._make_font(max(28, int(self.height * 0.045)), bold=True)
        self.score_note_font = self._make_font(max(30, int(self.height * 0.075)), bold=True)
        self.score_hint_font = self._make_font(max(18, int(self.height * 0.027)))
        self.running = True
        self.selected_index = None
        self.score_name = DEFAULT_SCORE_NAME
        self.melody_available = True
        self.score_chords = list(DEFAULT_SCORE)
        self.score_results = [None] * len(self.score_chords)
        self.score_index = 0
        self.import_button = pygame.Rect(0, 0, 180, 48)
        self.melody_button = pygame.Rect(0, 0, 190, 48)
        self.melody_enabled = bool(DEFAULT_MELODY_ENABLED)
        self.held_note_indices = set()
        self.note_sounds = {}
        self.melody_sounds = {}
        self.accompaniment_channels = []
        self.melody_channels = []
        self.accompaniment_events = []
        self.melody_events = []
        self.performance_schedule_end_ms = 0
        self._init_audio()
        self.keys, self.black_keys = self._build_keyboard()
        self.start_ticks = pygame.time.get_ticks()

    @staticmethod
    def _make_font(size, bold=False):
        """优先选用常见中文字体，确保曲谱区中文标签可读。"""
        windows_dir = os.environ.get("WINDIR", r"C:\Windows")
        for font_file in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
            font_path = os.path.join(windows_dir, "Fonts", font_file)
            if os.path.isfile(font_path):
                try:
                    font = pygame.font.Font(font_path, size)
                    font.set_bold(bold)
                    return font
                except (pygame.error, OSError):
                    continue
        font = pygame.font.Font(None, size)
        font.set_bold(bold)
        return font

    def _init_audio(self):
        """合成旋律音和伴奏分解音，避免依赖外部音频文件。"""
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(AUDIO_SAMPLE_RATE, -16, 1, 512)
            pygame.mixer.set_num_channels(16)
            channels = [pygame.mixer.Channel(i) for i in range(16)]
            self.accompaniment_channels = channels[:8]
            self.melody_channels = channels[8:]

            # 只合成伴奏所需的低音区与中音区 C、F、G 和弦音。
            midi_notes = set()
            bass_pattern = (7, 0, 4, 0)
            treble_pattern = (12, 19, 16, 19)
            for chord_name, root_midi in CHORD_ROOT_MIDI.items():
                bass_root = root_midi - 12
                for step in range(4):
                    midi_notes.add(bass_root + bass_pattern[step])
                    midi_notes.add(root_midi + treble_pattern[step])

            for midi_note in midi_notes:
                duration = max(0.32, ARPEGGIO_NOTE_SECONDS)
                self.note_sounds[midi_note] = self._make_tone_sound(
                    midi_note, duration, ACCOMPANIMENT_GAIN
                )

            melody_midi_notes = {
                NOTE_TO_MIDI[note]
                for measure in DEFAULT_MELODY_MEASURES
                for note in measure
                if note is not None
            }
            for midi_note in melody_midi_notes:
                self.melody_sounds[midi_note] = self._make_tone_sound(
                    midi_note, MELODY_NOTE_SECONDS, MELODY_GAIN
                )
        except pygame.error as exc:
            # 无音频设备时界面仍可使用，只关闭声音并给出提示。
            self.note_sounds.clear()
            self.melody_sounds.clear()
            self.accompaniment_channels.clear()
            self.melody_channels.clear()
            print(f"音频不可用，将静音运行：{exc}", file=sys.stderr)

    @staticmethod
    def _make_tone_sound(midi_note, duration_seconds, gain=1.0):
        """合成带轻微起音和衰减的和弦组成音。"""
        sample_count = int(AUDIO_SAMPLE_RATE * duration_seconds)
        frequency = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
        samples = array.array("h")
        for sample_index in range(sample_count):
            time_seconds = sample_index / AUDIO_SAMPLE_RATE
            attack = min(1.0, time_seconds / 0.015)
            envelope = attack * math.exp(-4.5 * time_seconds)
            # 加入较弱的二次、三次谐波，模拟拨弦音色。
            tone = (
                math.sin(2.0 * math.pi * frequency * time_seconds)
                + 0.24 * math.sin(2.0 * math.pi * frequency * 2 * time_seconds)
                + 0.08 * math.sin(2.0 * math.pi * frequency * 3 * time_seconds)
            )
            value = int(12000 * gain * envelope * tone / 1.32)
            samples.append(max(-32768, min(32767, value)))
        return pygame.mixer.Sound(buffer=samples.tobytes())

    @staticmethod
    def _maximize_window():
        """通过 Windows 窗口句柄最大化；其他平台保留普通可调整窗口。"""
        try:
            window_handle = pygame.display.get_wm_info().get("window")
            if window_handle:
                # SW_MAXIMIZE = 3。显示器最大化不等于全屏，标题栏仍然保留。
                ctypes.windll.user32.ShowWindow(window_handle, 3)
                ctypes.windll.user32.SetForegroundWindow(window_handle)
                ctypes.windll.user32.SetFocus(window_handle)
        except (AttributeError, OSError, TypeError):
            pass

    def _build_keyboard(self):
        white_height = int(self.height * WHITE_KEY_HEIGHT_RATIO)
        white_y = self.height - white_height
        key_width = self.width / 7.0

        keys = []
        for index, (note, frequency) in enumerate(zip(NOTE_NAMES, TARGET_FREQUENCIES_HZ)):
            left = round(index * key_width)
            right = round((index + 1) * key_width)
            rect = pygame.Rect(left, white_y, right - left, white_height)
            keys.append(PianoKey(note, frequency, rect, index))

        # 黑键放在相邻白键边界，使用真实钢琴的五个半音位置。
        # 边界索引表示左侧白键：C-D、D-E、F-G、G-A、A-B。
        black_key_boundaries = (0, 1, 3, 4, 5)
        black_width = key_width * BLACK_KEY_WIDTH_RATIO
        black_height = white_height * BLACK_KEY_HEIGHT_RATIO
        black_keys = []
        for boundary in black_key_boundaries:
            seam_x = (boundary + 1) * key_width
            rect = pygame.Rect(
                round(seam_x - black_width / 2),
                white_y,
                round(black_width),
                round(black_height),
            )
            black_keys.append(rect)
        return keys, black_keys

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type in (pygame.WINDOWRESIZED, pygame.WINDOWSIZECHANGED):
                # 窗口最大化或拖动调整大小后，按新客户区尺寸重新排布键盘。
                self.width, self.height = self.screen.get_size()
                self.font = self._make_font(max(18, int(self.height * 0.035)))
                self.score_title_font = self._make_font(max(28, int(self.height * 0.045)), bold=True)
                self.score_note_font = self._make_font(max(30, int(self.height * 0.075)), bold=True)
                self.score_hint_font = self._make_font(max(18, int(self.height * 0.027)))
                self.keys, self.black_keys = self._build_keyboard()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                self._toggle_melody()
            elif event.type == pygame.KEYDOWN:
                # 优先按物理扫描码识别，避免输入法或键盘布局转换字符后失配。
                key_index = KEY_INDEX_BY_SCANCODE.get(
                    getattr(event, "scancode", None)
                )
                # 再回退到键码和输入字符，兼容缺少扫描码的事件。
                if key_index is None:
                    key_index = KEY_INDEX_BY_CODE.get(event.key)
                if key_index is None:
                    key_index = KEY_INDEX_BY_CHAR.get(getattr(event, "unicode", "").lower())
                if key_index is not None:
                    # 字母键 C、F、G 依次选择三个和弦目标。
                    self._trigger_keyboard_note(key_index)
            elif event.type == pygame.KEYUP:
                key_index = KEY_INDEX_BY_SCANCODE.get(
                    getattr(event, "scancode", None)
                )
                if key_index is None:
                    key_index = KEY_INDEX_BY_CODE.get(event.key)
                if key_index is None:
                    key_index = KEY_INDEX_BY_CHAR.get(getattr(event, "unicode", "").lower())
                if key_index is not None:
                    self.held_note_indices.discard(key_index)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.melody_button.collidepoint(event.pos):
                    self._toggle_melody()
                    continue
                if self.import_button.collidepoint(event.pos):
                    self._import_score()
                    continue
                # 黑键绘制在白键上层且不参与命中；仅点击白键区域响应。
                if any(rect.collidepoint(event.pos) for rect in self.black_keys):
                    continue
                for key in self.keys:
                    if key.rect.collidepoint(event.pos):
                        self._press_key(key.index)
                        break

    def _press_key(self, index):
        if not 0 <= index < len(CHORD_TARGET_LABELS):
            return
        key = self.keys[index]
        self.selected_index = key.index
        chord_name = CHORD_TARGET_LABELS[index]
        measure_index = self.score_index
        self._queue_performance(chord_name, measure_index)
        self._judge_chord(chord_name)

    def _toggle_melody(self):
        """只切换旋律；和弦伴奏保持播放。"""
        self.melody_enabled = not self.melody_enabled
        if not self.melody_enabled:
            self.melody_events.clear()
            for channel in self.melody_channels:
                channel.stop()

    def _trigger_keyboard_note(self, index):
        """每次按下只触发一次，避免按住按键时重复弹奏。"""
        if index not in self.held_note_indices:
            self.held_note_indices.add(index)
            self._press_key(index)

    def _poll_keyboard_notes(self):
        """轮询按键状态，补足偶发丢失的 KEYDOWN 事件。"""
        pressed = pygame.key.get_pressed()
        windows_foreground = self._is_window_foreground()
        for index, key_code in enumerate(KEY_BINDINGS):
            is_pressed = bool(pressed[key_code])
            if windows_foreground:
                try:
                    # 仅在本程序窗口位于前台时查询 C/F/G 三个虚拟键。
                    is_pressed = is_pressed or bool(
                        ctypes.windll.user32.GetAsyncKeyState(
                            WINDOWS_VIRTUAL_KEYS[index]
                        ) & 0x8000
                    )
                except (AttributeError, OSError, TypeError):
                    pass
            if is_pressed:
                self._trigger_keyboard_note(index)
            else:
                self.held_note_indices.discard(index)

    def _is_window_foreground(self):
        """只在钢琴窗口前台时启用 Windows 键盘状态备用轮询。"""
        try:
            window_handle = pygame.display.get_wm_info().get("window")
            foreground_handle = ctypes.windll.user32.GetForegroundWindow()
            return bool(window_handle) and int(window_handle) == int(foreground_handle)
        except (AttributeError, OSError, TypeError, ValueError):
            return False

    def _play_midi(self, midi_note, melody=False):
        sound_bank = self.melody_sounds if melody else self.note_sounds
        channels = self.melody_channels if melody else self.accompaniment_channels
        sound = sound_bank.get(midi_note)
        if sound is None or not channels:
            return
        # 分配空闲声道，让低音与高音伴奏可以自然叠合。
        for channel in channels:
            if not channel.get_busy():
                channel.set_volume(1.0 if melody else 0.72)
                channel.play(sound)
                return
        # 声道意外全部占用时，使用最后一个声道继续响应按键。
        channels[-1].set_volume(1.0 if melody else 0.72)
        channels[-1].play(sound)

    def _queue_performance(self, chord_name, measure_index):
        """将一小节旋律和分解和弦排到已有播放段之后。"""
        root_midi = CHORD_ROOT_MIDI[chord_name]
        bass_root = root_midi - 12
        bass_pattern = (7, 0, 4, 0, 7, 0, 4, 0)
        treble_pattern = (12, 19, 16, 19, 12, 19, 16, 19)

        now_ms = pygame.time.get_ticks()
        # 后续预按内容排在当前播放段之后，不清除已排入的音符。
        start_ms = max(now_ms, self.performance_schedule_end_ms)
        step_ms = int(ARPEGGIO_STEP_SECONDS * 1000)
        for step in range(ARPEGGIO_STEPS_PER_MEASURE):
            due_ms = start_ms + step * step_ms
            self.accompaniment_events.append(
                (due_ms, bass_root + bass_pattern[step], root_midi + treble_pattern[step])
            )
        if self.melody_enabled and self.melody_available:
            measure = DEFAULT_MELODY_MEASURES[
                measure_index % len(DEFAULT_MELODY_MEASURES)
            ]
            beat_ms = int(MELODY_BEAT_SECONDS * 1000)
            for beat, note in enumerate(measure):
                if note is not None:
                    self.melody_events.append(
                        (start_ms + beat * beat_ms, NOTE_TO_MIDI[note])
                    )
        self.performance_schedule_end_ms = start_ms + int(AUDIO_DURATION_SECONDS * 1000)

    def _service_accompaniment(self):
        """根据时间戳播放到期的低音与高音伴奏，不阻塞界面刷新。"""
        now_ms = pygame.time.get_ticks()
        while self.accompaniment_events and self.accompaniment_events[0][0] <= now_ms:
            _, bass_midi, treble_midi = self.accompaniment_events.pop(0)
            self._play_midi(bass_midi)
            self._play_midi(treble_midi)

    def _service_melody(self):
        """按四分音符节拍播放旋律，曲谱显示仍仅保留和弦。"""
        if not self.melody_enabled:
            return
        now_ms = pygame.time.get_ticks()
        while self.melody_events and self.melody_events[0][0] <= now_ms:
            _, midi_note = self.melody_events.pop(0)
            self._play_midi(midi_note, melody=True)

    def _judge_chord(self, played_chord):
        if self.score_index >= len(self.score_chords):
            return
        current_index = self.score_index
        expected_chord = self.score_chords[current_index]
        self.score_results[current_index] = played_chord == expected_chord
        if played_chord == expected_chord:
            print(f"和弦正确：{played_chord}")
            self.score_index += 1
        else:
            print(f"和弦错误：选择 {played_chord}，当前应为 {expected_chord}")

    def _import_score(self):
        """从 TXT/CSV 导入和弦序列，例如 C,F,C,G。"""
        root = None
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                parent=root,
                title="导入和弦曲谱（按顺序排列）",
                filetypes=(("和弦 TXT/CSV", "*.txt *.csv"), ("所有文件", "*.*")),
            )
            if not path:
                return
            with open(path, "r", encoding="utf-8-sig") as score_file:
                content = score_file.read()

            # 允许逗号、空格、制表符和换行分隔；每行 // 后内容作为注释。
            content = "\n".join(line.split("//", 1)[0] for line in content.splitlines())
            tokens = [token.upper() for token in re.split(r"[\s,;]+", content) if token]
            invalid = [token for token in tokens if token not in CHORD_TARGET_LABELS]
            if not tokens or invalid:
                detail = ", ".join(invalid[:5]) if invalid else "文件中没有和弦"
                print(f"和弦曲谱导入失败：{detail}。仅支持 C、F、G。")
                return

            self.score_chords = tokens
            self.score_results = [None] * len(tokens)
            self.score_index = 0
            self.accompaniment_events.clear()
            self.melody_events.clear()
            self.performance_schedule_end_ms = pygame.time.get_ticks()
            self.melody_available = False
            for channel in self.melody_channels:
                channel.stop()
            self.score_name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            print(f"已导入和弦曲谱：{self.score_name}（{len(tokens)} 个和弦）")
        except (OSError, UnicodeError, ImportError) as exc:
            print(f"曲谱导入失败：{exc}", file=sys.stderr)
        finally:
            if root is not None:
                root.destroy()

    def _draw_score(self):
        """在上半区绘制当前和弦及前后三个和弦。"""
        score_bottom = self.height - self.keys[0].rect.height
        self.import_button.size = (max(130, int(self.width * 0.10)), max(40, int(self.height * 0.055)))
        self.import_button.topright = (self.width - 24, 18)
        self.melody_button.size = (
            max(170, int(self.width * 0.11)),
            max(40, int(self.height * 0.055)),
        )
        self.melody_button.topright = (
            self.import_button.left - 16,
            self.import_button.top,
        )

        title = self.score_title_font.render(f"曲谱：{self.score_name}", True, SCORE_TEXT_COLOR)
        self.screen.blit(title, (24, 20))

        button_color = (55, 125, 80) if self.melody_enabled else (105, 75, 75)
        pygame.draw.rect(self.screen, button_color, self.melody_button, border_radius=8)
        pygame.draw.rect(self.screen, (190, 200, 190), self.melody_button, width=2, border_radius=8)
        if self.melody_enabled and self.melody_available:
            melody_label = "旋律：开（M）"
        elif self.melody_enabled:
            melody_label = "无旋律数据"
        else:
            melody_label = "旋律：关（M）"
        melody_text = self.score_hint_font.render(melody_label, True, SCORE_TEXT_COLOR)
        self.screen.blit(
            melody_text,
            melody_text.get_rect(center=self.melody_button.center),
        )

        pygame.draw.rect(self.screen, IMPORT_BUTTON_COLOR, self.import_button, border_radius=8)
        pygame.draw.rect(self.screen, (170, 185, 205), self.import_button, width=2, border_radius=8)
        button_text = self.score_hint_font.render("导入曲谱", True, SCORE_TEXT_COLOR)
        self.screen.blit(button_text, button_text.get_rect(center=self.import_button.center))

        if self.score_index >= len(self.score_chords):
            status_text = "和弦进程完成！"
            status_color = SCORE_CORRECT_COLOR
        else:
            status_text = (
                f"当前和弦：{self.score_chords[self.score_index]}"
                "    点击前三键或按 C / F / G 选择；可提前输入，按顺序播放"
            )
            status_color = SCORE_TEXT_COLOR
        status = self.score_hint_font.render(status_text, True, status_color)
        self.screen.blit(status, status.get_rect(center=(self.width // 2, int(score_bottom * 0.25))))

        slot_width = self.width / 7.0
        box_width = int(slot_width * 0.72)
        box_height = max(70, int(score_bottom * 0.36))
        box_y = int(score_bottom * 0.43)
        for slot in range(7):
            chord_index = self.score_index + slot - 3
            if not 0 <= chord_index < len(self.score_chords):
                continue

            chord = self.score_chords[chord_index]
            result = self.score_results[chord_index]
            if result is True:
                color = SCORE_CORRECT_COLOR
            elif result is False:
                color = SCORE_WRONG_COLOR
            else:
                color = SCORE_TEXT_COLOR

            center_x = int((slot + 0.5) * slot_width)
            box = pygame.Rect(0, box_y, box_width, box_height)
            box.centerx = center_x
            is_current = chord_index == self.score_index
            fill = (55, 55, 55) if is_current else (38, 38, 38)
            pygame.draw.rect(self.screen, fill, box, border_radius=12)
            border_color = SCORE_ACTIVE_BORDER if is_current else (95, 95, 95)
            pygame.draw.rect(self.screen, border_color, box, width=3 if is_current else 1, border_radius=12)
            chord_surface = self.score_note_font.render(chord, True, color)
            self.screen.blit(chord_surface, chord_surface.get_rect(center=box.center))

            if slot < 3:
                role = "已弹奏"
            elif slot == 3:
                role = "现在"
            else:
                role = "即将弹奏"
            role_surface = self.score_hint_font.render(role, True, (175, 175, 175))
            self.screen.blit(role_surface, role_surface.get_rect(center=(center_x, box.bottom + role_surface.get_height())))

    def _draw(self):
        self.screen.fill(SCORE_BG_COLOR)
        elapsed_seconds = (pygame.time.get_ticks() - self.start_ticks) / 1000.0
        self._draw_score()

        # 先画白键，再画黑键，保证黑键覆盖白键边缘并保持纯黑不闪烁。
        for key in self.keys:
            key.draw(self.screen, elapsed_seconds, self.font, key.index == self.selected_index)
        for rect in self.black_keys:
            pygame.draw.rect(self.screen, BLACK_COLOR, rect)
            pygame.draw.rect(self.screen, (20, 20, 20), rect, width=2)

        pygame.display.flip()

    def run(self):
        try:
            while self.running:
                self._handle_events()
                self._poll_keyboard_notes()
                self._service_accompaniment()
                self._service_melody()
                self._draw()
                # tick 只限制循环帧率；刺激相位独立由 pygame.get_ticks() 计算。
                self.clock.tick(FPS)
        finally:
            pygame.quit()


def main():
    try:
        SSVEP_Piano().run()
    except pygame.error as exc:
        print(f"无法启动图形界面：{exc}", file=sys.stderr)
        print("请确认已安装 pygame，并检查当前显示环境。", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
