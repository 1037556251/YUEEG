# coding=utf-8
"""Baidu speech synthesis and WAV playback helpers."""

import json
import os
import tempfile
import wave
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen

import pyaudio


class DemoError(Exception):
    """Raised when the speech service cannot synthesize playable audio."""


def _check_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise InterruptedError("语音播放已取消")


def _response_error(body):
    text = body.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text.strip() or "语音服务返回空响应"
    if isinstance(payload, dict):
        return payload.get("err_msg") or payload.get("error_description") or text
    return text


def TTS(TEXT="你好", PER=3, SPD=5, PIT=5, VOL=5, AUE=6, cancel_check=None):
    """Synthesize and play speech. GUI callers should invoke this in a worker.

    Credentials are read from ``BAIDU_TTS_API_KEY`` and
    ``BAIDU_TTS_SECRET_KEY``. This player intentionally accepts WAV only,
    because ``wave``/PyAudio cannot decode the MP3 format returned by AUE=3.
    """
    if AUE != 6:
        raise DemoError("当前播放器只支持 WAV 格式，请将 AUE 设置为 6。")
    if not TEXT or not str(TEXT).strip():
        raise DemoError("没有可播放的文本。")

    api_key = os.environ.get("BAIDU_TTS_API_KEY", "").strip()
    secret_key = os.environ.get("BAIDU_TTS_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise DemoError(
            "未配置百度语音凭据。请设置 BAIDU_TTS_API_KEY 和 "
            "BAIDU_TTS_SECRET_KEY 环境变量。"
        )

    token_url = "https://aip.baidubce.com/oauth/2.0/token"
    tts_url = "https://tsn.baidu.com/text2audio"
    params = urlencode({
        "grant_type": "client_credentials",
        "client_id": api_key,
        "client_secret": secret_key,
    }).encode("utf-8")

    _check_cancelled(cancel_check)
    try:
        with urlopen(Request(token_url, params), timeout=5) as response:
            token_result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        raise DemoError("获取语音授权失败：{}".format(exc)) from exc

    token = token_result.get("access_token")
    if not token:
        reason = token_result.get("error_description") or token_result.get("error") or "未返回 access_token"
        raise DemoError("获取语音授权失败：{}".format(reason))
    if "audio_tts_post" not in token_result.get("scope", "").split():
        raise DemoError("当前百度语音凭据没有文本转语音权限（audio_tts_post）。")

    _check_cancelled(cancel_check)
    query = urlencode({
        "tok": token,
        "tex": quote_plus(str(TEXT)),
        "per": PER,
        "spd": SPD,
        "pit": PIT,
        "vol": VOL,
        "aue": AUE,
        "cuid": "123456PYTHON",
        "lan": "zh",
        "ctp": 1,
    }).encode("utf-8")
    try:
        with urlopen(Request(tts_url, query), timeout=10) as response:
            audio_bytes = response.read()
            content_type = response.headers.get("Content-Type", "").lower()
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise DemoError("语音合成请求失败：{}".format(exc)) from exc

    if not content_type.startswith("audio/"):
        raise DemoError("语音合成失败：{}".format(_response_error(audio_bytes)))
    _check_cancelled(cancel_check)

    temp_path = None
    audio_file = None
    player = None
    stream = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name
            temp_file.write(audio_bytes)

        audio_file = wave.open(temp_path, "rb")
        player = pyaudio.PyAudio()
        stream = player.open(
            format=player.get_format_from_width(audio_file.getsampwidth()),
            channels=audio_file.getnchannels(),
            rate=audio_file.getframerate(),
            output=True,
        )
        while True:
            _check_cancelled(cancel_check)
            chunk = audio_file.readframes(1024)
            if not chunk:
                break
            stream.write(chunk)
    except InterruptedError:
        raise
    except (wave.Error, OSError, ValueError) as exc:
        raise DemoError("无法播放语音数据：{}".format(exc)) from exc
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            finally:
                stream.close()
        if audio_file is not None:
            audio_file.close()
        if player is not None:
            player.terminate()
        if temp_path is not None:
            try:
                os.remove(temp_path)
            except OSError:
                pass


if __name__ == "__main__":
    TTS(TEXT="你好")
