# -*- coding: utf-8 -*-
"""七键钢琴布局的曲谱驱动 SSVEP 刺激界面。

运行：python piano_ssvep.py
依赖：pygame（python -m pip install pygame）
可选：tinysoundfont（python -m pip install tinysoundfont），用于读取 piano.sf2。

频率及目标刷新率在文件顶部配置。程序使用 pygame 的单调运行时钟按
绝对时间计算每个键的相位，不依靠逐帧累加或 sleep；实际可呈现的闪烁
精度仍受显示器刷新率、垂直同步和操作系统调度限制。
"""

import sys
import ctypes
import math
import re
import os
import glob
import importlib.util
import importlib.machinery

import numpy as np
import pygame
from piano_score import chord_display_label, chord_midis_or_root, parse_score
from stimulus_backend import FlickerBlockBackend, NewtonRingBackend
from config import (
    STIMULUS_PARADIGM, NEWTON_RING_RM, NEWTON_RING_GRID_STEP, NEWTON_RING_C,
    NEWTON_RING_CONTRAST, NEWTON_RING_RADIUS_FRACTION,
    NEWTON_RING_MARKER_DIAMETER_FRACTION, NEWTON_RING_PHASE_OFFSET,
    NEWTON_RING_REFRESH_RATE_HZ, PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
    PIANO_SINGLE_TARGET_FREQUENCIES_HZ,
    PIANO_BLOCK_STIMULUS_SIZE_SCALE, PIANO_CIRCLES_STIMULUS_SIZE_SCALE,
)


def _load_tiny_soundfont_module():
    """加载 TinySoundFont 扩展，兼容 CPython 3.8 的包装层注解问题。"""
    try:
        from tinysoundfont import _tinysoundfont
        return _tinysoundfont
    except (ImportError, TypeError):
        # Python 包通常已先成功载入底层扩展，只在类型注解处报错。
        loaded_module = sys.modules.get("tinysoundfont._tinysoundfont")
        if loaded_module is not None:
            return loaded_module
        # 当前 CPython 3.8 wheel 的 Python 包含 3.10 联合类型注解，直接加载底层扩展。
        for root in sys.path:
            candidates = glob.glob(os.path.join(root, "tinysoundfont", "_tinysoundfont*.pyd"))
            if not candidates:
                continue
            extension_path = candidates[0]
            loader = importlib.machinery.ExtensionFileLoader("_tinysoundfont", extension_path)
            spec = importlib.util.spec_from_file_location(
                "_tinysoundfont", extension_path, loader=loader
            )
            if spec is not None:
                module = importlib.util.module_from_spec(spec)
                loader.exec_module(module)
                return module
    return None


TINY_SOUNDFONT = _load_tiny_soundfont_module()

try:
    # 在项目中运行时从共享配置读取参数；复制到其他目录后则使用下方默认值。
    from config import (
        PIANO_ACCOMPANIMENT_GAIN as ACCOMPANIMENT_GAIN,
        PIANO_MELODY_ENABLED as DEFAULT_MELODY_ENABLED,
        PIANO_DISPLAY_REFRESH_RATE_HZ as DISPLAY_REFRESH_RATE_HZ,
        PIANO_MELODY_GAIN as MELODY_GAIN,
        PIANO_SSVEP_TARGET_FREQUENCIES_HZ as TARGET_FREQUENCIES_HZ,
        PIANO_TARGET_DISPLAY_ORDER as TARGET_DISPLAY_ORDER,
        PIANO_BETA_AUDIO_DELAY_SECONDS as BETA_AUDIO_DELAY_SECONDS,
    )
except ImportError:
    # 独立运行且无法导入项目 config.py 时使用的备用参数。
    TARGET_FREQUENCIES_HZ = (6.0, 6.67, 7.5, 8.57, 9.0, 10.0, 11.0)  # C4–B4 七个琴键对应的 SSVEP 频率，单位 Hz。
    TARGET_DISPLAY_ORDER = (0, 1, 2, 3, 4, 5, 6)  # 屏幕位置→频率索引；独立运行时按原顺序显示。
    DISPLAY_REFRESH_RATE_HZ = 60  # 刺激循环的目标刷新率，单位 Hz；宜与显示器刷新率一致。
    DEFAULT_MELODY_ENABLED = True  # 启动时是否默认播放曲谱旋律。
    ACCOMPANIMENT_GAIN = 0.45  # 伴奏音量倍率；增大后分解和弦更响。
    MELODY_GAIN = 1.40  # 旋律音量倍率；过大可能造成音频削波。
    BETA_AUDIO_DELAY_SECONDS = 0.8  # Beta 模式确认识别后到播放音符的延迟，单位秒。


# --------------------------- 可调整的显示参数 ---------------------------
NOTE_NAMES = ("C4", "D4", "E4", "F4", "G4", "A4", "B4")  # 七个白键显示的音名，顺序对应琴键布局。
CHORD_TARGET_LABELS = ("C", "F", "G")  # 未载入曲谱时使用的默认识别类别。
WHITE_PITCH_CLASSES = (0, 2, 4, 5, 7, 9, 11)  # C 大调白键在十二平均律中的半音索引。
BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)  # 五个黑键对应的半音索引。
ROOT_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5,
                      "G": 7, "A": 9, "B": 11}  # 音名到半音索引的映射，用于解析曲谱根音。
ROOT_SEMITONE_NAMES = ("C", "C#", "D", "Eb", "E", "F",
                       "F#", "G", "Ab", "A", "Bb", "B")  # 十二个半音索引对应的显示名称。
LETTER_SCANCODES = {"A": 4, "B": 5, "C": 6, "D": 7,
                    "E": 8, "F": 9, "G": 10}  # pygame 键盘事件中的字母物理键扫描码。
FULLSCREEN = False                # False 使用窗口模式；True 可切换为全屏
MAXIMIZE_ON_START = True           # 窗口模式下启动后默认最大化
WINDOW_SIZE = (2560, 1440)        # 窗口模式的初始宽、高，单位像素。
FPS = DISPLAY_REFRESH_RATE_HZ     # 主循环帧率上限，建议与显示器刷新率一致。
WHITE_KEY_HEIGHT_RATIO = 0.56    # 白键高度占窗口高度的比例；上方剩余区域用于显示曲谱。
BLACK_KEY_WIDTH_RATIO = 0.42      # 黑键宽度相对白键宽度的比例。
BLACK_KEY_HEIGHT_RATIO = 0.60     # 黑键高度相对白键高度的比例。
LIGHT_COLOR = (245, 245, 245)     # 旧式键面闪烁的亮相颜色，RGB。
DARK_COLOR = (75, 75, 75)         # 旧式键面闪烁的暗相颜色，RGB。
NEXT_TARGET_BG_COLOR = (255, 220, 220)  # 下一个目标琴键的背景色，RGB。
STIMULUS_DARK_GRAY = (0, 0, 0)  # 方块/圆形刺激亮相的深色，RGB。
STIMULUS_DIM_COLOR = (255, 255, 255)  # 方块/圆形刺激暗相的颜色，纯白；与琴键提示色解耦。
BLACK_COLOR = (0, 0, 0)           # 装饰黑键的固定颜色，避免随刺激闪烁。
LABEL_COLOR = (20, 20, 20)  # 琴键音名或目标标签的默认文字颜色，RGB。
SELECTED_BORDER_COLOR = (40, 130, 230)  # 手动选中琴键的边框颜色，RGB。
SCORE_TEXT_COLOR = (245, 245, 245)  # 曲谱区域普通文字颜色，RGB。
SCORE_WRONG_COLOR = (240, 70, 70)  # 曲谱中错误结果的标记颜色，RGB。
SCORE_CORRECT_COLOR = (70, 220, 120)  # 曲谱中正确结果的标记颜色，RGB。
SCORE_ACTIVE_BORDER = (255, 205, 55)  # 当前曲谱目标的边框颜色，RGB。
SCORE_BG_COLOR = (30, 30, 30)  # 曲谱面板背景色，RGB。
IMPORT_BUTTON_COLOR = (65, 85, 115)  # 导入曲谱按钮的强调色，RGB。

AUDIO_SAMPLE_RATE = 44100  # 音频采样率，单位 Hz；与 SF2 音源播放采样率匹配。
SOUNDFONT_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "piano.sf2")  # SoundFont 音源目录。
SOUNDFONT_FILENAME = "SalamanderGrandPiano-V3+20200602.sf2"  # 默认使用的 SoundFont 文件名。
AUDIO_DURATION_SECONDS = 3.0       # 默认曲目每小节时长，单位秒；导入曲目按速度和拍数计算。
BEATS_PER_MEASURE = 4  # 默认每小节拍数。
SUBDIVISIONS_PER_BEAT = 2          # 每拍细分数；2 表示按八分音符安排分解和弦。
ARPEGGIO_STEP_SECONDS = AUDIO_DURATION_SECONDS / (BEATS_PER_MEASURE * SUBDIVISIONS_PER_BEAT)  # 分解和弦相邻音符间隔，单位秒。
ARPEGGIO_NOTE_SECONDS = ARPEGGIO_STEP_SECONDS * 0.92  # 每个分解和弦音符的播放时长，略短于间隔以留出断音。
MELODY_BEAT_SECONDS = AUDIO_DURATION_SECONDS / BEATS_PER_MEASURE  # 默认每拍时长，单位秒。
MELODY_NOTE_SECONDS = MELODY_BEAT_SECONDS * 0.92  # 默认旋律音符时长，略短于一拍以避免音符重叠。


class PianoKey:
    """钢琴白键，以及映射到该键的动态和弦触发目标。"""

    def __init__(self, note, frequency_hz, rect, index, position=None):
        self.note = note
        self.frequency_hz = float(frequency_hz)
        self.rect = pygame.Rect(rect)
        self.index = index
        # 屏幕位置与频率索引解耦：position 决定横向位置与圆形刺激的纵向段位。
        self.position = index if position is None else int(position)

    def draw(self, surface, elapsed_seconds, font, stimulation_active=False,
             selected=False, next_target=False, target_label=None,
             target_frequency_hz=None, marker_frame=None,
             stimulus_value=None, paradigm="circles"):
        background = NEXT_TARGET_BG_COLOR if next_target else LIGHT_COLOR
        pygame.draw.rect(surface, background, self.rect)
        if target_label is not None:
            # 按屏幕位置循环分配上、中、下三段：第 1 键上、第 2 键中、第 3 键下。
            section_index = self.position % 3
            section_top = self.rect.top + self.rect.height * section_index // 3
            section_bottom = self.rect.top + self.rect.height * (section_index + 1) // 3
            block_area = pygame.Rect(
                self.rect.left,
                section_top,
                self.rect.width,
                max(1, section_bottom - section_top),
            )
            block_area.inflate_ip(
                -round(block_area.width * 0.3),
                -round(block_area.height * 0.3),
            )
            block_area.inflate_ip(
                -round(block_area.width * (1.0 - PIANO_BLOCK_STIMULUS_SIZE_SCALE)),
                -round(block_area.height * (1.0 - PIANO_BLOCK_STIMULUS_SIZE_SCALE)),
            )
            circle_center_y = None
            if paradigm == "circles":
                # 圆形模式纵向仍分三段，只在中段、下段交替放置，避开顶部标签。
                circle_section = 1 if (self.position % 2 == 0) else 2
                circle_top = self.rect.top + self.rect.height * circle_section // 3
                circle_bottom = self.rect.top + self.rect.height * (circle_section + 1) // 3
                circle_center_y = (circle_top + circle_bottom) // 2
            _draw_target_marker(
                surface, self.rect, target_label, target_frequency_hz,
                elapsed_seconds, stimulation_active, font, marker_frame,
                stimulus_value,
                block_area=block_area,
                label_at_top=True,
                paradigm=paradigm,
                marker_at_bottom=True,
                circle_center_y=circle_center_y,
            )
        pygame.draw.rect(surface, (25, 25, 25), self.rect, width=2)
        if selected:
            pygame.draw.rect(surface, SELECTED_BORDER_COLOR, self.rect, width=5)


def _draw_target_marker(surface, rect, label, frequency_hz, elapsed_seconds,
                        stimulation_active, font, marker_frame=None,
                        stimulus_value=None, block_area=None,
                        label_at_top=False, paradigm="circles",
                        marker_at_bottom=False, circle_center_y=None):
    """在实际琴键位置绘制目标闪烁点及根音标签。"""
    is_bright = (stimulus_value >= 128 if stimulus_value is not None else
                 (not stimulation_active or
                  (elapsed_seconds * float(frequency_hz)) % 1.0 < 0.5))
    color = STIMULUS_DARK_GRAY if is_bright else STIMULUS_DIM_COLOR
    center = rect.center
    radius = max(
        1, round(
            max(5, int(min(rect.width, rect.height) * 0.15)) * 0.8
            * PIANO_CIRCLES_STIMULUS_SIZE_SCALE
        )
    )
    if paradigm == "block":
        # 方块刺激画在调用方指定的白键分区；未启动时保持白色，启动后黑白交替。
        if block_area is not None:
            if not stimulation_active:
                block_color = STIMULUS_DIM_COLOR
            elif stimulus_value is not None:
                block_color = (STIMULUS_DARK_GRAY if stimulus_value >= 128
                               else STIMULUS_DIM_COLOR)
            else:
                block_color = (STIMULUS_DARK_GRAY if is_bright
                               else STIMULUS_DIM_COLOR)
            pygame.draw.rect(surface, block_color, block_area)
    elif paradigm == "circles":
        # 圆形刺激的纵向位置由调用方按中/下段交替给出，缺省时仍居中。
        circle_center = center if circle_center_y is None else (center[0], circle_center_y)
        pygame.draw.circle(surface, color, circle_center, radius)
        small_radius = max(1, int(radius * 0.28))
        orbit_radius = radius + small_radius * 2
        for dot_index in range(8):
            angle = math.radians(dot_index * 45 - 90)
            dot_center = (
                round(circle_center[0] + orbit_radius * math.cos(angle)),
                round(circle_center[1] + orbit_radius * math.sin(angle)),
            )
            pygame.draw.circle(surface, color, dot_center, small_radius)
    elif marker_frame is not None:
        rgb = np.repeat(marker_frame.T[:, :, None], 3, axis=2)
        marker_surface = pygame.surfarray.make_surface(rgb)
        # 牛顿环帧中环外底面设为透明，以露出琴键背景。
        background_gray = int(np.bincount(marker_frame.ravel(), minlength=256).argmax())
        marker_surface.set_colorkey((background_gray, background_gray, background_gray))
        marker_center = center
        if marker_at_bottom:
            # 白键牛顿环放在键底部，避开覆盖白键上沿的黑键。
            marker_center = (
                center[0],
                rect.bottom - marker_surface.get_height() // 2
                - max(2, int(rect.height * 0.025)),
            )
        surface.blit(marker_surface, marker_surface.get_rect(center=marker_center))
    # 标签固定使用深色并置于刺激区域上方，避免随亮暗相位一起闪烁。
    label_surface = font.render(label, True, LABEL_COLOR)
    if label_at_top:
        label_rect = label_surface.get_rect(
            midtop=(center[0], rect.top + max(6, int(rect.height * 0.04)))
        )
    else:
        label_rect = label_surface.get_rect(center=center)
    surface.blit(label_surface, label_rect)
    frequency_surface = font.render("{:g} Hz".format(float(frequency_hz)), True, LABEL_COLOR)
    frequency_rect = frequency_surface.get_rect(
        midtop=(center[0], label_rect.bottom + max(2, int(rect.height * 0.01)))
    )
    surface.blit(frequency_surface, frequency_rect)


def _root_pitch_class(symbol):
    match = re.match(r"^([A-G])([#b]?)", str(symbol).strip(), re.IGNORECASE)
    if not match:
        return None
    letter, accidental = match.groups()
    pitch_class = ROOT_PITCH_CLASSES[letter.upper()]
    if accidental == "#":
        pitch_class += 1
    elif accidental == "b":
        pitch_class -= 1
    return pitch_class % 12


def _score_target_roots(chords):
    """提取曲谱根音，按 C 到 B 的半音位置去重并排序。"""
    roots_by_pitch = {}
    for chord in chords:
        match = re.match(r"^([A-G][#b]?)", str(chord).strip(), re.IGNORECASE)
        if not match:
            raise ValueError("和弦“{}”没有可识别的根音".format(chord))
        root = match.group(1)
        pitch_class = _root_pitch_class(root)
        roots_by_pitch.setdefault(pitch_class, root)
    return [roots_by_pitch[pitch] for pitch in sorted(roots_by_pitch)]


class SSVEP_Piano:
    """钢琴布局 SSVEP 界面及主事件循环。"""

    def __init__(self, integrated=False, hosted=False, beta_mode=False,
                 on_targets_changed=None, can_import_score=None,
                 paradigm=STIMULUS_PARADIGM, comparison_mode=False,
                 single_target_mode=False, target_frequencies_hz=None,
                 on_recheck=None):
        self.integrated = bool(integrated)
        self.hosted = bool(hosted)
        self.on_recheck = on_recheck
        self.beta_mode = bool(beta_mode)
        self.comparison_mode = bool(comparison_mode)
        self.single_target_mode = bool(single_target_mode)
        self._target_frequency_override = (
            tuple(float(value) for value in target_frequencies_hz)
            if target_frequencies_hz is not None else
            tuple(float(value) for value in PIANO_SINGLE_TARGET_FREQUENCIES_HZ)
        )
        if (len(self._target_frequency_override) != 7 or
                any(not math.isfinite(value) or value <= 0
                    for value in self._target_frequency_override)):
            raise ValueError("单目标模式需要恰好 7 个有限正数目标频率。")
        self.single_target_index = 0
        self.single_target_round = 1
        self.single_target_completed_indices = set()
        self.active_target_index = None
        self.target_phases_rad = None
        self.comparison_target_index = 0 if self.comparison_mode else None
        # 校准模式在曲谱区上方显示的两行文字：当前指向 + 上一次判定结果。
        self.calibration_status_text = None
        self.calibration_result_text = None
        self.calibration_result_ok = None
        self._frequency_override = None
        self.on_targets_changed = on_targets_changed
        self.can_import_score = can_import_score
        self.paradigm = paradigm if paradigm in ("block", "ring", "circles") else "block"
        self.stimulus_frame_index = 0
        self.stimulus_backend = None
        self.target_roots = (
            [note[:-1] for note in NOTE_NAMES]
            if self.comparison_mode or self.single_target_mode
            else list(CHORD_TARGET_LABELS)
        )
        self.target_pitch_classes = [
            _root_pitch_class(root) for root in self.target_roots
        ]
        if len(TARGET_FREQUENCIES_HZ) != len(NOTE_NAMES):
            raise ValueError("必须为 C4 至 B4 配置恰好 7 个目标频率。")
        if any(float(frequency) <= 0 for frequency in TARGET_FREQUENCIES_HZ):
            raise ValueError("目标频率必须为正数。")

        pygame.mixer.pre_init(AUDIO_SAMPLE_RATE, -16, 2, 512)
        pygame.init()
        if self.integrated:
            # 嵌入 PyQt 界面时使用离屏画布；hosted 模式仍保留独立钢琴窗口。
            self.screen = pygame.Surface((960, 540))
        else:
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
        self.score_name = "未导入曲谱"
        self.score_load_error = ""
        self.score_loaded = False
        self.melody_available = False
        self.score_measures = []
        self.score_chords = []
        self.score_step_info = []
        self.score_melody = None
        self.score_accompaniment = None
        self.score_beats = BEATS_PER_MEASURE
        self.score_tempo = None
        self.score_measure_seconds = 0.0
        self.score_results = []
        self.score_index = 0
        self.import_button = pygame.Rect(0, 0, 180, 48)
        self.melody_button = pygame.Rect(0, 0, 190, 48)
        self.auto_play_button = pygame.Rect(0, 0, 190, 48)
        self.start_button = pygame.Rect(0, 0, 220, 48)
        self.auto_playing = False
        self.auto_play_start_ms = 0
        self.stimulation_started = False
        self.stimulation_start_ticks = 0
        self.beta_play_queue = []
        self.melody_enabled = bool(DEFAULT_MELODY_ENABLED)
        self.held_note_indices = set()
        self.note_sounds = {}
        self.melody_sounds = {}
        self.soundfont_engine = None
        self.accompaniment_channels = []
        self.melody_channels = []
        self.accompaniment_events = []
        self.melody_events = []
        self.performance_schedule_end_ms = 0
        self._init_audio()
        self.keys, self.black_keys = self._build_keyboard()
        self._load_score_file(
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "pianotxt", "小星星2_piano.txt"),
            use_soundfont=False,
        )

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
                pygame.mixer.init(AUDIO_SAMPLE_RATE, -16, 2, 512)
            pygame.mixer.set_num_channels(16)
            channels = [pygame.mixer.Channel(i) for i in range(16)]
            self.accompaniment_channels = channels[:8]
            self.melody_channels = channels[8:]
        except pygame.error as exc:
            # 无音频设备时界面仍可使用，只关闭声音并给出提示。
            self.note_sounds.clear()
            self.melody_sounds.clear()
            self.accompaniment_channels.clear()
            self.melody_channels.clear()
            print(f"音频不可用，将静音运行：{exc}", file=sys.stderr)

    def _prepare_score_audio(self, score, use_soundfont=True):
        """曲谱导入后加载钢琴音源并准备该曲目音符，避免启动阶段耗时。"""
        if not self.accompaniment_channels:
            return

        if use_soundfont:
            self._load_soundfont()

        accompaniment_notes = set()
        for chord in score["chords"]:
            for midi_note in chord_midis_or_root(chord):
                accompaniment_notes.add(midi_note)
                accompaniment_notes.add(midi_note - 12)
        for measure in score.get("accompaniment", []):
            for midi_note, _ in measure:
                accompaniment_notes.update(
                    midi_note if isinstance(midi_note, (tuple, list)) else (midi_note,)
                )
        accompaniment_notes.discard(None)
        for midi_note in accompaniment_notes:
            if midi_note not in self.note_sounds:
                self.note_sounds[midi_note] = self._make_tone_sound(
                    midi_note, max(0.32, ARPEGGIO_NOTE_SECONDS), ACCOMPANIMENT_GAIN
                )

        melody_notes = set()
        for measure in score["melody"]:
            for midi_note, _ in measure:
                melody_notes.update(
                    midi_note if isinstance(midi_note, (tuple, list)) else (midi_note,)
                )
        melody_notes.discard(None)
        for midi_note in melody_notes:
            if midi_note not in self.melody_sounds:
                self.melody_sounds[midi_note] = self._make_tone_sound(
                    midi_note, MELODY_NOTE_SECONDS, MELODY_GAIN
                )

    def _load_soundfont(self):
        """延迟加载本地大钢琴 SF2，避免程序启动时解析大音源。"""
        if self.soundfont_engine is not None or TINY_SOUNDFONT is None:
            return

        soundfont_path = os.path.join(SOUNDFONT_DIRECTORY, SOUNDFONT_FILENAME)
        if not os.path.isfile(soundfont_path) and os.path.isdir(SOUNDFONT_DIRECTORY):
            available = glob.glob(os.path.join(SOUNDFONT_DIRECTORY, "*.sf2"))
            if available:
                soundfont_path = available[0]
        if not os.path.isfile(soundfont_path):
            print("未找到 piano.sf2 音源，将使用程序合成音。", file=sys.stderr)
            return

        try:
            engine = TINY_SOUNDFONT.SoundFont(soundfont_path)
            engine.set_output(
                TINY_SOUNDFONT.OutputMode.StereoInterleaved,
                AUDIO_SAMPLE_RATE,
                -6.0,
            )
            engine.set_max_voices(64)
            engine.channel_set_bank(0, 0)
            engine.channel_set_preset_number(0, 0, False)
            self.soundfont_engine = engine
            print(f"已加载钢琴音源：{os.path.basename(soundfont_path)}")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"钢琴 SF2 加载失败，将使用合成音：{exc}", file=sys.stderr)

    def _make_tone_sound(self, midi_note, duration_seconds, gain=1.0):
        """优先使用钢琴采样音源，SF2 不可用时回退到合成音。"""
        if self.soundfont_engine is not None:
            try:
                return self._render_soundfont_note(midi_note, duration_seconds, gain)
            except (RuntimeError, ValueError, BufferError) as exc:
                print(f"SF2 音符渲染失败，将回退为合成音：{exc}", file=sys.stderr)

        sample_count = int(AUDIO_SAMPLE_RATE * duration_seconds)
        frequency = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
        times = np.arange(sample_count, dtype=np.float64) / AUDIO_SAMPLE_RATE
        # 钢琴高阶泛音衰减更快；轻微失谐模拟同音多弦产生的自然拍频。
        partial_weights = (1.0, 0.52, 0.30, 0.19, 0.12, 0.075, 0.045)
        tone = np.zeros(sample_count, dtype=np.float64)
        for harmonic, weight in enumerate(partial_weights, start=1):
            inharmonic_ratio = harmonic * math.sqrt(1.0 + 0.00008 * harmonic * harmonic)
            partial_frequency = frequency * inharmonic_ratio
            decay_seconds = 1.25 / (1.0 + 0.48 * (harmonic - 1))
            tone += weight * np.exp(-times / decay_seconds) * np.sin(
                2.0 * math.pi * partial_frequency * times
            )

        # 基音的微小双弦失谐让长音更有真实钢琴的厚度。
        detuned_frequency = frequency * (2.0 ** (0.35 / 1200.0))
        tone += 0.12 * np.exp(-times / 0.012) * np.sin(
            2.0 * math.pi * frequency * 3.7 * times
        )
        tone += (650.0 / 10500.0) * np.sin(
            2.0 * math.pi * detuned_frequency * times
        )
        attack = np.minimum(1.0, times / 0.004)
        # 末尾做短淡出，避免音频缓冲被截断时出现咔声。
        release = np.clip((duration_seconds - times) / 0.025, 0.0, 1.0)
        samples = np.clip(
            10500.0 * gain * attack * release * tone / 2.37,
            -32768,
            32767,
        ).astype(np.int16)
        return pygame.mixer.Sound(buffer=samples.tobytes())

    def _render_soundfont_note(self, midi_note, duration_seconds, gain):
        """渲染立体声钢琴采样，并保留琴键释放后的自然尾音。"""
        engine = self.soundfont_engine
        hold_frames = max(1, int(AUDIO_SAMPLE_RATE * duration_seconds))
        release_frames = int(AUDIO_SAMPLE_RATE * 0.55)
        frame_bytes = 2 * 4  # 立体声，每声道 float32
        audio_buffer = bytearray((hold_frames + release_frames) * frame_bytes)

        # 每个缓存音符独立渲染，避免上一个音的琴弦尾音混进下一个音。
        engine.reset()
        engine.channel_set_bank(0, 0)
        engine.channel_set_preset_number(0, 0, False)
        engine.channel_note_on(0, int(midi_note), 0.82)
        engine.render(memoryview(audio_buffer)[:hold_frames * frame_bytes])
        engine.channel_note_off(0, int(midi_note))
        engine.render(memoryview(audio_buffer)[hold_frames * frame_bytes:])
        engine.reset()

        samples = np.frombuffer(audio_buffer, dtype=np.float32).reshape((-1, 2)).astype(np.float64)
        samples *= float(gain) * 32767.0
        # 淡出最后 20 ms，防止被缓存长度截断时产生轻微爆音。
        fade_frames = min(len(samples), int(AUDIO_SAMPLE_RATE * 0.02))
        samples[-fade_frames:] *= np.linspace(1.0, 0.0, fade_frames)[:, None]
        samples = np.clip(samples, -32768, 32767).astype(np.int16)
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
        for position in range(len(NOTE_NAMES)):
            # 频率索引由显示顺序决定，屏幕位置仍从 0 递增，二者解耦。
            frequency_index = TARGET_DISPLAY_ORDER[position]
            left = round(position * key_width)
            right = round((position + 1) * key_width)
            rect = pygame.Rect(left, white_y, right - left, white_height)
            keys.append(
                PianoKey(
                    NOTE_NAMES[frequency_index],
                    TARGET_FREQUENCIES_HZ[frequency_index],
                    rect,
                    frequency_index,
                    position=position,
                )
            )

        # 黑键放在相邻白键边界，使用真实钢琴的五个半音位置。
        # 边界索引表示左侧白键：C-D、D-E、F-G、G-A、A-B。
        black_key_boundaries = (0, 1, 3, 4, 5)
        safe_widths = []
        for key in keys:
            marker_radius = max(5, int(min(key.rect.size) * 0.15))
            dot_radius = max(3, int(marker_radius * 0.28))
            safe_widths.append(
                key.rect.width - 2 * (marker_radius + 3 * dot_radius) - 4
            )
        safe_black_width = min(safe_widths)
        safe_black_width = max(1, safe_black_width)
        black_width = min(key_width * BLACK_KEY_WIDTH_RATIO, safe_black_width)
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

    @property
    def target_frequencies(self):
        if self._frequency_override is not None:
            return list(self._frequency_override[:len(self.target_roots)])
        if self.single_target_mode:
            return list(self._target_frequency_override)
        return list(TARGET_FREQUENCIES_HZ[:len(self.target_roots)])

    def set_target_frequencies(self, frequencies_hz):
        """整体替换七个白键的目标频率（频率校准结果用）。

        与 ``PIANO_TARGET_DISPLAY_ORDER`` 无关：这里的第 i 个值对应屏幕上
        第 i 个键，校准模式与采集模式的槽位顺序都是屏幕顺序。
        """
        if frequencies_hz is None:
            self._frequency_override = None
            self._notify_targets_changed()
            return
        values = [float(value) for value in frequencies_hz]
        if len(values) != len(NOTE_NAMES):
            raise ValueError("目标频率必须是 7 个")
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("目标频率必须是有限正数")
        if len(set(round(value, 6) for value in values)) != len(values):
            raise ValueError("目标频率不能重复")
        self._frequency_override = tuple(values)
        self._notify_targets_changed()

    def _target_index_for_pitch(self, pitch_class):
        try:
            return self.target_pitch_classes.index(int(pitch_class) % 12)
        except ValueError:
            return None

    def _notify_targets_changed(self):
        self._setup_stimulus_backend()
        if self.on_targets_changed is not None:
            self.on_targets_changed(
                list(self.target_roots), self.target_frequencies
            )

    def _setup_stimulus_backend(self):
        frequencies = self.target_frequencies
        phases = self.target_phases_rad
        if phases is None or len(phases) != len(frequencies):
            phases = tuple(index * 0.5 * math.pi
                           for index in range(len(frequencies)))
        targets = [
            {"id": index, "frequency": frequency, "phase": float(phases[index])}
            for index, frequency in enumerate(frequencies)
        ]
        if self.paradigm == "ring":
            backend = NewtonRingBackend(
                rm=NEWTON_RING_RM, grid_step=NEWTON_RING_GRID_STEP,
                spatial_scale=NEWTON_RING_C,
                contrast=NEWTON_RING_CONTRAST,
                radius_fraction=NEWTON_RING_RADIUS_FRACTION,
                phase_offset=NEWTON_RING_PHASE_OFFSET,
            )
        else:
            # 圆形模式不读取后端帧，但仍用方块后端管理目标频率和试次生命周期。
            backend = FlickerBlockBackend(
                square_wave=True, square_wave_modulo=True
            )
        if backend is not None:
            backend.setup(targets, FPS)
        self.stimulus_backend = backend

    def set_stimulus_paradigm(self, paradigm):
        if self.stimulation_started:
            raise RuntimeError("请先停止钢琴刺激，再切换视觉范式")
        if paradigm not in ("block", "ring", "circles"):
            raise ValueError("刺激范式必须是 block、ring 或 circles")
        self.paradigm = paradigm
        self._setup_stimulus_backend()

    def set_target_phases(self, phases_rad):
        """设置每个目标的刺激初相（弧度）；None 表示回到旧的交替初相。"""
        if phases_rad is None:
            self.target_phases_rad = None
            return
        values = tuple(float(value) for value in phases_rad)
        if len(values) != len(self.target_frequencies):
            raise ValueError("初相数量必须与目标频率数量一致")
        self.target_phases_rad = values
        self._setup_stimulus_backend()

    def set_comparison_mode(self, enabled):
        """切换对比采集目标映射，采集模式固定为七个白键。"""
        if self.stimulation_started:
            raise RuntimeError("请先停止钢琴刺激，再切换对比采集模式")
        self.comparison_mode = bool(enabled)
        if self.comparison_mode:
            self.target_roots = [note[:-1] for note in NOTE_NAMES]
            self.comparison_target_index = 0
        elif self.score_loaded:
            self.target_roots = _score_target_roots(self.score_chords)
            self.comparison_target_index = None
        else:
            self.target_roots = list(CHORD_TARGET_LABELS)
            self.comparison_target_index = None
        self.target_pitch_classes = [
            _root_pitch_class(root) for root in self.target_roots
        ]
        self._notify_targets_changed()

    def set_single_target_mode(self, enabled, target_frequencies_hz=None):
        """切换随机单目标采集显示，并同步七个目标频率。"""
        if self.stimulation_started:
            raise RuntimeError("请先停止钢琴刺激，再切换单目标采集模式")
        if target_frequencies_hz is not None:
            frequencies = tuple(float(value) for value in target_frequencies_hz)
            if (len(frequencies) != 7 or
                    any(not math.isfinite(value) or value <= 0 for value in frequencies)):
                raise ValueError("单目标模式需要恰好 7 个有限正数目标频率。")
            self._target_frequency_override = frequencies
        self.single_target_mode = bool(enabled)
        if self.single_target_mode:
            self.comparison_mode = False
            self.target_roots = [note[:-1] for note in NOTE_NAMES]
            self.single_target_index = 0
            self.single_target_round = 1
            self.single_target_completed_indices.clear()
        elif self.comparison_mode:
            self.target_roots = [note[:-1] for note in NOTE_NAMES]
        elif self.score_loaded:
            self.target_roots = _score_target_roots(self.score_chords)
        else:
            self.target_roots = list(CHORD_TARGET_LABELS)
        self.target_pitch_classes = [_root_pitch_class(root) for root in self.target_roots]
        self._notify_targets_changed()

    def _target_index_for_letter(self, letter):
        letter = str(letter).upper()
        matches = [
            index for index, root in enumerate(self.target_roots)
            if root[0].upper() == letter
        ]
        return matches[0] if len(matches) == 1 else None

    def _target_index_for_key_event(self, event):
        if pygame.K_1 <= event.key <= pygame.K_7:
            index = event.key - pygame.K_1
            if index < len(self.target_roots):
                return index
        scancode_letters = {value: key for key, value in LETTER_SCANCODES.items()}
        letter = scancode_letters.get(getattr(event, "scancode", None))
        if letter is None:
            unicode_text = getattr(event, "unicode", "")
            letter = unicode_text[0].upper() if unicode_text else None
        return self._target_index_for_letter(letter) if letter else None

    def _target_shortcut_pressed(self, target_index, pressed):
        """轮询数字快捷键及不冲突的和弦根音字母键。"""
        number_key = pygame.K_1 + target_index
        if pressed[number_key]:
            return True
        letter_index = self._target_index_for_letter(
            self.target_roots[target_index][0]
        )
        if letter_index == target_index:
            letter_key = pygame.key.key_code(
                self.target_roots[target_index][0].lower()
            )
            if pressed[letter_key]:
                return True
        if self._is_window_foreground():
            try:
                if ctypes.windll.user32.GetAsyncKeyState(ord(str(target_index + 1))) & 0x8000:
                    return True
                if letter_index == target_index and ctypes.windll.user32.GetAsyncKeyState(
                    ord(self.target_roots[target_index][0].upper())
                ) & 0x8000:
                    return True
            except (AttributeError, OSError, TypeError):
                pass
        return False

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
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self._start_auto_play()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                if self.on_recheck is not None and (self.integrated or self.hosted):
                    self.on_recheck()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                if not (self.integrated or self.hosted):
                    self._start_stimulation()
            elif event.type == pygame.KEYDOWN:
                target_index = self._target_index_for_key_event(event)
                if target_index is not None:
                    self._trigger_keyboard_note(target_index)
            elif event.type == pygame.KEYUP:
                target_index = self._target_index_for_key_event(event)
                if target_index is not None:
                    self.held_note_indices.discard(target_index)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.start_button.collidepoint(event.pos):
                    if not (self.integrated or self.hosted):
                        self._start_stimulation()
                    continue
                if self.melody_button.collidepoint(event.pos):
                    self._toggle_melody()
                    continue
                if self.auto_play_button.collidepoint(event.pos):
                    self._start_auto_play()
                    continue
                if self.import_button.collidepoint(event.pos):
                    self._import_score()
                    continue
                # 黑键优先命中；只有属于当前曲谱根音目标的琴键才触发和弦。
                black_hit = False
                for black_index, rect in enumerate(self.black_keys):
                    if rect.collidepoint(event.pos):
                        black_hit = True
                        target_index = self._target_index_for_pitch(
                            BLACK_PITCH_CLASSES[black_index]
                        )
                        if target_index is not None:
                            self._press_key(target_index)
                        break
                if black_hit:
                    continue
                for key in self.keys:
                    if key.rect.collidepoint(event.pos):
                        target_index = self._target_index_for_pitch(
                            WHITE_PITCH_CLASSES[key.index]
                        )
                        if target_index is not None:
                            self._press_key(target_index)
                        break

    def _start_stimulation(self):
        """启动或重新开始刺激，并以此刻作为闪烁相位的共同起点。"""
        if not self.score_loaded and not (self.integrated or self.hosted):
            return
        self.stimulation_started = True
        self.stimulation_start_ticks = pygame.time.get_ticks()

    def submit_ssvep_result(self, index):
        """把在线分类结果映射为曲谱根音对应的和弦输入。"""
        if not 0 <= int(index) < len(self.target_roots):
            return False
        return self._press_key(int(index))

    def _expected_chord_root(self):
        if not self.score_loaded or self.score_index >= len(self.score_chords):
            return None
        return _root_pitch_class(self.score_chords[self.score_index])

    def _matches_current_chord(self, target_index):
        expected_root = self._expected_chord_root()
        if (expected_root is not None and
                expected_root == self.target_pitch_classes[target_index]):
            return True
        if self.score_loaded and self.score_index < len(self.score_results):
            self.score_results[self.score_index] = False
        expected = (
            self.score_chords[self.score_index]
            if expected_root is not None else "无待演奏和弦"
        )
        predicted = self.target_roots[target_index]
        print("识别为 {}，当前应弹 {}；已跳过演奏。".format(predicted, expected))
        return False

    def start_hosted_stimulation(self, active_target_index=None):
        """由 SSVEP 主窗口启动钢琴视觉刺激。"""
        self.stimulation_started = True
        self.active_target_index = active_target_index
        self.stimulation_start_ticks = pygame.time.get_ticks()
        self.stimulus_frame_index = 0
        phases = self.target_phases_rad or [0.0] * len(self.target_frequencies)
        for index, frequency in enumerate(self.target_frequencies):
            if active_target_index is None or index == active_target_index:
                self.stimulus_backend.start(
                    index, frequency,
                    phases[index] if index < len(phases) else index * 0.5 * math.pi,
                    float("inf"),
                )

    def stop_hosted_stimulation(self):
        self.stimulation_started = False
        self.active_target_index = None
        if self.stimulus_backend is not None:
            self.stimulus_backend.stop()

    def update_frame(self):
        """由宿主 Qt 定时器驱动一帧，避免启动第二个事件循环。"""
        if not self.running:
            return
        self._handle_events()
        if not self.integrated:
            self._poll_keyboard_notes()
        self._service_accompaniment()
        self._service_melody()
        self._service_auto_play()
        self._service_beta_play_queue()
        self._draw()
        if self.stimulation_started:
            self.stimulus_frame_index += 1

    def _service_beta_play_queue(self):
        """延迟到期后只调度音频，不改动识别和曲谱判定状态。"""
        if not self.beta_play_queue:
            return
        now_ms = pygame.time.get_ticks()
        while self.beta_play_queue and self.beta_play_queue[0][0] <= now_ms:
            due_ms, chord_name, measure_index, duration_beats, play_melody = (
                self.beta_play_queue.pop(0)
            )
            # 只排音频，不再重新判分或改动曲谱进度。
            self._queue_performance(
                chord_name, measure_index, start_ms=due_ms,
                duration_beats=duration_beats, play_melody=play_melody,
            )

    def _press_key(self, index):
        # 自动演奏期间锁定手动输入，避免改变当前曲谱进度。
        if not self.score_loaded or self.auto_playing:
            return False
        if not 0 <= index < len(self.target_roots):
            return False
        chord_name = self.target_roots[index]
        if not self._matches_current_chord(index):
            return False
        self.selected_index = self.target_pitch_classes[index]
        measure_index, chord_index, chord_count = self.score_step_info[self.score_index]
        score_chord = self.score_chords[self.score_index]
        duration_beats = self.score_beats / chord_count
        play_melody = chord_index == 0
        if self.beta_mode:
            # 所有输入来源共用 Beta 延迟：确认和推进曲谱立即完成，只延后音频。
            self._judge_chord(chord_name)
            due_ms = pygame.time.get_ticks() + int(round(
                BETA_AUDIO_DELAY_SECONDS * 1000.0
            ))
            self.beta_play_queue.append((
                due_ms, score_chord, measure_index, duration_beats, play_melody,
            ))
            self.beta_play_queue.sort(key=lambda item: item[0])
        else:
            self._queue_performance(
                score_chord, measure_index,
                duration_beats=duration_beats,
                play_melody=play_melody,
            )
            self._judge_chord(chord_name)
        return True

    def _toggle_melody(self):
        """只切换旋律；和弦伴奏保持播放。"""
        if not self.score_loaded:
            return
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
        """轮询目标数字键及无歧义的根音字母键，补足偶发丢失的 KEYDOWN。"""
        pressed = pygame.key.get_pressed()
        for index in range(len(self.target_roots)):
            is_pressed = self._target_shortcut_pressed(index, pressed)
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

    def _start_auto_play(self):
        """按曲谱顺序排入所有和弦；旋律开关开启时与伴奏同步播放。"""
        if not self.score_loaded or self.auto_playing:
            return

        self.score_results = [None] * len(self.score_chords)
        self.score_index = 0
        # 自动播放排在已经接受的预按内容之后，避免打断正在播放的音符。
        self.auto_play_start_ms = max(pygame.time.get_ticks(), self.performance_schedule_end_ms)
        measure_ms = max(1, int(self.score_measure_seconds * 1000))
        for measure_index, measure in enumerate(self.score_measures):
            segment_ms = measure_ms / len(measure)
            for chord_index, chord_name in enumerate(measure):
                self._queue_performance(
                    chord_name, measure_index,
                    start_ms=self.auto_play_start_ms + int(measure_index * measure_ms + chord_index * segment_ms),
                    duration_beats=self.score_beats / len(measure),
                    play_melody=chord_index == 0,
                )
        self.auto_playing = True

    def _service_auto_play(self):
        """依据小节时间更新曲谱游标和已完成标记，不阻塞画面刷新。"""
        if not self.auto_playing:
            return
        now_ms = pygame.time.get_ticks()
        measure_ms = max(1, int(self.score_measure_seconds * 1000))
        elapsed_ms = now_ms - self.auto_play_start_ms
        completed = 0
        for measure_index, measure in enumerate(self.score_measures):
            measure_complete = True
            for chord_index, _ in enumerate(measure):
                end_ms = (measure_index + (chord_index + 1) / len(measure)) * measure_ms
                if elapsed_ms >= end_ms:
                    completed += 1
                else:
                    measure_complete = False
                    break
            if not measure_complete:
                break
        for index in range(completed):
            self.score_results[index] = True
        self.score_index = completed
        if completed >= len(self.score_chords):
            self.auto_playing = False

    def _queue_performance(self, chord_name, measure_index, start_ms=None,
                           duration_beats=None, play_melody=True):
        """将一小节旋律和分解和弦排到已有播放段之后。"""
        chord_tones = chord_midis_or_root(chord_name)

        now_ms = pygame.time.get_ticks()
        # 后续预按内容排在当前播放段之后，不清除已排入的音符。
        if start_ms is None:
            start_ms = max(now_ms, self.performance_schedule_end_ms)
        duration_beats = self.score_beats if duration_beats is None else duration_beats
        duration_seconds = self.score_measure_seconds * duration_beats / self.score_beats
        if self.score_accompaniment and play_melody:
            beat_offset = 0.0
            for midi_note, note_beats in self.score_accompaniment[measure_index]:
                due_ms = int(
                    start_ms + beat_offset * self.score_measure_seconds * 1000
                    / self.score_beats
                )
                if midi_note is not None:
                    notes = midi_note if isinstance(midi_note, (tuple, list)) else (midi_note,)
                    for note in notes:
                        self.accompaniment_events.append((due_ms, None, note))
                beat_offset += note_beats
        elif not self.score_accompaniment and chord_tones:
            step_count = max(1, int(round(duration_beats * SUBDIVISIONS_PER_BEAT)))
            step_ms = duration_seconds * 1000 / step_count
            for step in range(step_count):
                due_ms = int(start_ms + step * step_ms)
                chord_note = chord_tones[step % len(chord_tones)]
                bass_note = chord_tones[step % len(chord_tones)] - 12
                self.accompaniment_events.append((due_ms, bass_note, chord_note))
        if play_melody and self.melody_enabled and self.melody_available:
            beat_offset = 0.0
            for midi_note, note_beats in self.score_melody[measure_index]:
                if midi_note is not None:
                    due_ms = start_ms + int(
                        beat_offset * self.score_measure_seconds * 1000 / self.score_beats
                    )
                    notes = midi_note if isinstance(midi_note, (tuple, list)) else (midi_note,)
                    for note in notes:
                        self.melody_events.append((due_ms, note))
                beat_offset += note_beats
        self.performance_schedule_end_ms = max(
            self.performance_schedule_end_ms,
            start_ms + int(duration_seconds * 1000),
        )
        # 多个延迟音频事件可能重叠，按时间排序后逐帧触发。
        self.accompaniment_events.sort(key=lambda event: event[0])
        self.melody_events.sort(key=lambda event: event[0])
    def _service_accompaniment(self):
        """根据时间戳播放到期的低音与高音伴奏，不阻塞界面刷新。"""
        now_ms = pygame.time.get_ticks()
        while self.accompaniment_events and self.accompaniment_events[0][0] <= now_ms:
            _, bass_midi, treble_midi = self.accompaniment_events.pop(0)
            if bass_midi is not None:
                self._play_midi(bass_midi)
            if treble_midi is not None:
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
        expected_root = _root_pitch_class(expected_chord)
        played_root = _root_pitch_class(played_chord)
        if expected_root is None or played_root is None:
            print("当前和弦根音无法识别：{}".format(chord_display_label(expected_chord)))
            return
        self.score_results[current_index] = played_root == expected_root
        if played_root == expected_root:
            print(f"和弦正确：{played_chord}")
            self.score_index += 1
        else:
            print(f"和弦错误：选择 {played_chord}，当前应为 {expected_chord}")

    def _import_score(self):
        """导入带和弦、速度和可选旋律的钢琴曲谱文本。"""
        if self.can_import_score is not None and not self.can_import_score():
            print("当前正在进行识别，请在本轮识别结束后再导入曲谱。", file=sys.stderr)
            return
        root = None
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askopenfilename(
                parent=root,
                title="导入钢琴曲谱",
                filetypes=(("钢琴曲谱 TXT", "*.txt"), ("旧版 TXT/CSV", "*.csv"), ("所有文件", "*.*")),
            )
            if not path:
                return
            self._load_score_file(path)
        except (OSError, UnicodeError, ImportError, ValueError) as exc:
            print(f"曲谱导入失败：{exc}", file=sys.stderr)
        finally:
            if root is not None:
                root.destroy()

    def _load_score_file(self, path, prepare_audio=True, use_soundfont=True):
        """从指定文件加载曲谱，供默认曲谱和手动导入共用。"""
        try:
            with open(path, "r", encoding="utf-8-sig") as score_file:
                content = score_file.read()

            score = parse_score(content)
            target_roots = (
                [note[:-1] for note in NOTE_NAMES] if self.comparison_mode
                else _score_target_roots(score["chords"])
            )
            if len(target_roots) < 2:
                raise ValueError("曲谱至少需要包含 2 种不同根音，才能进行多目标识别")
            if len(target_roots) > len(TARGET_FREQUENCIES_HZ):
                raise ValueError(
                    "曲谱包含 {} 种不同根音，当前最多支持 {} 个同时识别目标".format(
                        len(target_roots), len(TARGET_FREQUENCIES_HZ)
                    )
                )
            if prepare_audio:
                self._prepare_score_audio(score, use_soundfont=use_soundfont)
            self.score_measures = [list(measure) for measure in score["measures"]]
            self.score_chords = score["chords"]
            self.score_step_info = [
                (measure_index, chord_index, len(measure))
                for measure_index, measure in enumerate(self.score_measures)
                for chord_index, _ in enumerate(measure)
            ]
            self.score_melody = score["melody"] or None
            self.score_accompaniment = score.get("accompaniment") or None
            self.score_beats = score["beats"]
            self.score_tempo = score["tempo"]
            self.target_roots = target_roots
            self.target_pitch_classes = [
                _root_pitch_class(root) for root in self.target_roots
            ]
            self.score_measure_seconds = 60.0 * self.score_beats / self.score_tempo
            self.score_results = [None] * len(self.score_chords)
            self.score_index = 0
            self.beta_play_queue.clear()
            self.auto_playing = False
            self.accompaniment_events.clear()
            self.melody_events.clear()
            self.performance_schedule_end_ms = pygame.time.get_ticks()
            self.melody_available = self.score_melody is not None
            for channel in self.melody_channels:
                channel.stop()
            self.score_name = score["title"]
            if self.score_name == "未命名曲目":
                self.score_name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].rsplit(".", 1)[0]
            self.score_loaded = True
            self.score_load_error = ""
            self._notify_targets_changed()
            print(f"已导入曲谱：{self.score_name}（{len(self.score_measures)} 小节，{len(self.score_chords)} 个和弦，{self.score_tempo} BPM）")
        except (OSError, UnicodeError, ImportError, ValueError) as exc:
            self.score_load_error = str(exc)
            print(f"曲谱导入失败：{exc}", file=sys.stderr)

    def _draw_score(self):
        """在上半区绘制当前和弦及前后三个和弦。"""
        score_bottom = self.height - self.keys[0].rect.height
        self.import_button.size = (max(130, int(self.width * 0.10)), max(40, int(self.height * 0.055)))
        self.import_button.topright = (self.width - 24, 18)
        self.start_button.topleft = (24, 78)
        self.melody_button.size = (
            max(170, int(self.width * 0.11)),
            max(40, int(self.height * 0.055)),
        )
        self.melody_button.topright = (
            self.import_button.left - 16,
            self.import_button.top,
        )
        self.auto_play_button.size = (
            max(170, int(self.width * 0.11)),
            max(40, int(self.height * 0.055)),
        )
        self.auto_play_button.topright = (
            self.melody_button.left - 16,
            self.import_button.top,
        )
        title_text = f"曲谱：{self.score_name}"
        if self.score_loaded:
            title_text += "  ·  {} BPM  ·  {} 拍/小节".format(
                self.score_tempo, self.score_beats
            )
        if self.single_target_mode:
            title_text += "  ·  随机单目标采集"
        elif self.comparison_mode:
            title_text += "  ·  三范式对比采集"
        elif self.beta_mode:
            title_text += "  ·  Beta 延迟触发"
        title = self.score_title_font.render(title_text, True, SCORE_TEXT_COLOR)
        self.screen.blit(title, (24, 20))

        if not (self.integrated or self.hosted):
            start_color = (65, 95, 145) if self.score_loaded else (75, 75, 75)
            pygame.draw.rect(self.screen, start_color, self.start_button, border_radius=8)
            pygame.draw.rect(self.screen, (190, 205, 225), self.start_button, width=2, border_radius=8)
            if not self.score_loaded:
                start_label = "请先导入曲谱"
            else:
                start_label = "重新开始（空格）" if self.stimulation_started else "开始（空格）"
            start_text = self.score_hint_font.render(start_label, True, SCORE_TEXT_COLOR)
            self.screen.blit(start_text, start_text.get_rect(center=self.start_button.center))
        button_color = (75, 75, 75) if not self.score_loaded else (
            (55, 125, 80) if self.melody_enabled else (105, 75, 75)
        )
        pygame.draw.rect(self.screen, button_color, self.melody_button, border_radius=8)
        pygame.draw.rect(self.screen, (190, 200, 190), self.melody_button, width=2, border_radius=8)
        if not self.score_loaded:
            melody_label = "导入曲谱后可用"
        elif self.melody_enabled and self.melody_available:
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

        if not self.score_loaded:
            auto_color = (75, 75, 75)
        else:
            auto_color = (145, 105, 45) if self.auto_playing else (65, 105, 145)
        pygame.draw.rect(self.screen, auto_color, self.auto_play_button, border_radius=8)
        pygame.draw.rect(self.screen, (190, 200, 210), self.auto_play_button, width=2, border_radius=8)
        if not self.score_loaded:
            auto_label = "导入曲谱后可用"
        else:
            auto_label = "自动演奏中" if self.auto_playing else "自动演奏（P）"
        auto_text = self.score_hint_font.render(auto_label, True, SCORE_TEXT_COLOR)
        self.screen.blit(auto_text, auto_text.get_rect(center=self.auto_play_button.center))

        pygame.draw.rect(self.screen, IMPORT_BUTTON_COLOR, self.import_button, border_radius=8)
        pygame.draw.rect(self.screen, (170, 185, 205), self.import_button, width=2, border_radius=8)
        button_text = self.score_hint_font.render("导入曲谱", True, SCORE_TEXT_COLOR)
        self.screen.blit(button_text, button_text.get_rect(center=self.import_button.center))

        if getattr(self, "calibration_status_text", None):
            status = self.score_hint_font.render(
                self.calibration_status_text, True, SCORE_TEXT_COLOR)
            self.screen.blit(
                status,
                status.get_rect(center=(self.width // 2, int(score_bottom * 0.22))))
            if getattr(self, "calibration_result_text", None):
                color = (SCORE_CORRECT_COLOR if self.calibration_result_ok
                         else SCORE_WRONG_COLOR)
                result = self.score_hint_font.render(
                    self.calibration_result_text, True, color)
                self.screen.blit(
                    result,
                    result.get_rect(center=(self.width // 2,
                                            int(score_bottom * 0.34))))
            return
        if self.single_target_mode:
            target_index = min(max(int(self.single_target_index), 0), 6)
            status_text = "七频率同时闪烁；本试次评估目标 {} · {:.3g} Hz。第 {} 轮".format(
                NOTE_NAMES[target_index], self.target_frequencies[target_index],
                self.single_target_round,
            )
            status_color = SCORE_TEXT_COLOR
            status = self.score_hint_font.render(status_text, True, status_color)
            self.screen.blit(status, status.get_rect(center=(self.width // 2, int(score_bottom * 0.25))))
            slot_width = self.width / 7.0
            box_width = int(slot_width * 0.72)
            box_height = max(70, int(score_bottom * 0.36))
            box_y = int(score_bottom * 0.43)
            for index, note in enumerate(NOTE_NAMES):
                box = pygame.Rect(0, box_y, box_width, box_height)
                box.centerx = int((index + 0.5) * slot_width)
                current = index == target_index
                fill = (238, 105, 170) if current else (
                    (55, 55, 55) if index in self.single_target_completed_indices
                    else (38, 38, 38)
                )
                pygame.draw.rect(self.screen, fill, box, border_radius=12)
                pygame.draw.rect(self.screen, SCORE_ACTIVE_BORDER if current else (95, 95, 95),
                                 box, width=3 if current else 1, border_radius=12)
                label = "{}\n{:.3g} Hz".format(note, self.target_frequencies[index])
                text = self.score_hint_font.render(label, True, SCORE_TEXT_COLOR)
                self.screen.blit(text, text.get_rect(center=box.center))
            return
        if self.comparison_mode:
            status_text = "三范式采集：{}；每键 {} 次，按空格采集一次。".format(
                " → ".join(NOTE_NAMES),
                PIANO_COMPARE_REPETITIONS_PER_WHITE_KEY,
            )
            status_color = SCORE_TEXT_COLOR
        elif not self.score_loaded:
            status_text = (
                "曲谱导入失败：{}".format(self.score_load_error)
                if self.score_load_error else "请先导入曲谱文件，导入后才能演奏。"
            )
            status_color = SCORE_WRONG_COLOR if self.score_load_error else SCORE_TEXT_COLOR
        elif self.score_index >= len(self.score_chords):
            status_text = "和弦进程完成！"
            status_color = SCORE_CORRECT_COLOR
        else:
            if self.hosted:
                start_hint = "刺激进行中" if self.stimulation_started else "等待 EEG 刺激"
            elif self.auto_playing:
                start_hint = "自动演奏中"
            else:
                start_hint = "已开始" if self.stimulation_started else "未开始：按空格或点击开始"
            measure_index, chord_index, chord_count = self.score_step_info[self.score_index]
            status_text = (
                f"{start_hint}    第 {measure_index + 1} 小节和弦 {chord_index + 1}/{chord_count}："
                f"{chord_display_label(self.score_chords[self.score_index])}"
                "    点击对应琴键或按 1–{} 选择；根音目标按琴键位置排列".format(
                    len(self.target_roots)
                )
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
            chord_surface = self.score_note_font.render(chord_display_label(chord), True, color)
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
        elapsed_seconds = (
            (pygame.time.get_ticks() - self.stimulation_start_ticks) / 1000.0
            if self.stimulation_started
            else 0.0
        )
        self._draw_score()
        if self.single_target_mode:
            target_index = self.single_target_index
            next_target_pitch = self.target_pitch_classes[target_index]
        elif self.comparison_mode:
            target_index = self.comparison_target_index
            next_target_pitch = (
                self.target_pitch_classes[target_index]
                if target_index is not None and
                0 <= target_index < len(self.target_pitch_classes)
                else None
            )
        else:
            next_target_pitch = self._expected_chord_root()

        # 先画白键，再画黑键，保证黑键覆盖白键边缘并保持纯黑不闪烁。
        for key in self.keys:
            pitch_class = WHITE_PITCH_CLASSES[key.index]
            target_index = self._target_index_for_pitch(pitch_class)
            target_active = self.stimulation_started and (
                self.active_target_index is None or
                target_index == self.active_target_index
            )
            target_elapsed = elapsed_seconds if target_active else 0.0
            key.draw(
                self.screen,
                target_elapsed,
                self.font,
                stimulation_active=target_active,
                selected=pitch_class == self.selected_index,
                next_target=(pitch_class == next_target_pitch or
                             (self.single_target_mode and
                              target_index == self.single_target_index)),
                target_label=(self.target_roots[target_index]
                              if target_index is not None else None),
                target_frequency_hz=(self.target_frequencies[target_index]
                                     if target_index is not None else None),
                marker_frame=(self._piano_ring_frame(target_index, key.rect.size,
                                                     target_elapsed)
                              if target_index is not None and self.paradigm == "ring"
                              else None),
                stimulus_value=(self.stimulus_backend.next_frame(
                    target_index, self.stimulus_frame_index, elapsed_seconds,
                    key.rect.size,
                ) if target_index is not None and target_active and self.paradigm == "block"
                and self.stimulation_started else None),
                paradigm=self.paradigm,
            )

        for black_index, rect in enumerate(self.black_keys):
            pitch_class = BLACK_PITCH_CLASSES[black_index]
            target_index = self._target_index_for_pitch(pitch_class)
            background = NEXT_TARGET_BG_COLOR if pitch_class == next_target_pitch else BLACK_COLOR
            pygame.draw.rect(self.screen, background, rect)
            if target_index is not None:
                _draw_target_marker(
                    self.screen, rect, self.target_roots[target_index],
                    self.target_frequencies[target_index], elapsed_seconds,
                    self.stimulation_started, self.score_hint_font,
                    self._piano_ring_frame(target_index, rect.size, elapsed_seconds)
                    if self.paradigm == "ring" else None,
                    self.stimulus_backend.next_frame(
                        target_index, self.stimulus_frame_index, elapsed_seconds,
                        rect.size,
                    ) if target_index is not None and self.paradigm == "block"
                    and self.stimulation_started else None,
                    label_at_top=True,
                    paradigm=self.paradigm,
                )
            pygame.draw.rect(self.screen, (20, 20, 20), rect, width=2)
            if pitch_class == self.selected_index:
                pygame.draw.rect(self.screen, SELECTED_BORDER_COLOR, rect, width=4)

        if not self.integrated:
            pygame.display.flip()

    def _piano_ring_frame(self, target_index, rect_size, elapsed_seconds):
        diameter = max(
            8, int(min(rect_size) * NEWTON_RING_MARKER_DIAMETER_FRACTION)
        )
        return self.stimulus_backend.next_frame(
            target_index, self.stimulus_frame_index, elapsed_seconds,
            (diameter, diameter),
        )

    def run(self):
        try:
            while self.running:
                self.update_frame()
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
