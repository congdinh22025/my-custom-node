"""NPC Ghép các đoạn: nối thẳng tối đa 8 video giai đoạn 1 đã lưu, kèm nhạc lấy từ clip gốc.

Dùng khi chia clip tại cú cắt cảnh và chạy từng đoạn với prompt riêng. Không trộn hình ở chỗ nối.
"""
import os
import subprocess

import numpy as np
import torch

from . import _ffmpeg_exe
from .guide_loader import VIDEO_EXT, _input_videos, probe, read_audio

TRONG = "(trống)"
TIENG_DOAN = "(tiếng của từng đoạn)"
THU_MUC = "NPCAI/MotionSwap"
FPS = 24
SO_O = 8


def _out_dir():
    import folder_paths
    return folder_paths.get_output_directory()


def _saved_clips():
    """Video trong output/NPCAI/MotionSwap, mới nhất trước. Có bản -audio thì bỏ bản không tiếng trùng tên."""
    try:
        d = os.path.join(_out_dir(), *THU_MUC.split("/"))
        names = [f for f in os.listdir(d) if f.lower().endswith(VIDEO_EXT)]
        have = set(names)
        names = [f for f in names if os.path.splitext(f)[0] + "-audio" + os.path.splitext(f)[1] not in have]
        names.sort(key=lambda f: os.path.getmtime(os.path.join(d, f)), reverse=True)
        return [f"{THU_MUC}/{f}" for f in names]
    except Exception:
        return []


def _path(name):
    base = os.path.abspath(_out_dir())
    p = os.path.abspath(os.path.join(base, name))
    if os.path.commonpath([base, p]) != base or not os.path.isfile(p):
        raise FileNotFoundError(f"Không thấy video đoạn: {name}")
    return p


def _frames(path, W, H):
    vf = f"fps={FPS}:start_time=0,scale={W}:{H}:flags=lanczos:force_original_aspect_ratio=increase,crop={W}:{H}"
    r = subprocess.run([_ffmpeg_exe(), "-loglevel", "error", "-i", path, "-an", "-vf", vf, "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg đọc video lỗi: " + r.stderr.decode(errors="replace")[:400])
    n = len(r.stdout) // (W * H * 3)
    if n == 0:
        raise RuntimeError(f"Không đọc được khung nào: {path}")
    return np.frombuffer(r.stdout[: n * W * H * 3], np.uint8).reshape(n, H, W, 3)


class NPCJoinClips:
    @classmethod
    def INPUT_TYPES(cls):
        clips = [TRONG] + _saved_clips()
        req = {f"doan_{i}": (clips, {"default": TRONG, "tooltip":
                                     "Video đã lưu trong output/NPCAI/MotionSwap, mới nhất ở trên. Vừa chạy xong chưa thấy thì bấm phím R"})
               for i in range(1, SO_O + 1)}
        req["nhac"] = ([TIENG_DOAN] + _input_videos(), {"default": TIENG_DOAN, "tooltip":
                       "Chọn clip gốc để lấy nhạc liền mạch, không bị ngắt ở chỗ nối"})
        req["nhac_bat_dau_giay"] = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01,
                                              "tooltip": "Đoạn 1 bắt đầu từ giây mấy của clip gốc"})
        return {"required": req}

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "info")
    FUNCTION = "join"
    CATEGORY = "tela/npc bridge"

    @classmethod
    def IS_CHANGED(cls, **kw):
        stamps = []
        for i in range(1, SO_O + 1):
            name = kw.get(f"doan_{i}", TRONG)
            if name != TRONG:
                try:
                    stamps.append(os.path.getmtime(_path(name)))
                except Exception:
                    return float("nan")
        return f"{stamps}_{sorted(kw.items())}"

    @classmethod
    def VALIDATE_INPUTS(cls, **kw):
        # tự kiểm vì danh sách trong menu có thể cũ hơn thư mục output
        for i in range(1, SO_O + 1):
            name = kw.get(f"doan_{i}", TRONG)
            if name != TRONG:
                try:
                    _path(name)
                except Exception as e:
                    return str(e)
        return True

    def join(self, nhac, nhac_bat_dau_giay, **kw):
        names = [kw.get(f"doan_{i}", TRONG) for i in range(1, SO_O + 1)]
        names = [n for n in names if n != TRONG]
        if not names:
            raise ValueError("NPC Ghép các đoạn: chưa chọn đoạn nào")
        paths = [_path(n) for n in names]
        W, H = probe(paths[0])[:2]
        parts, lines, at = [], [], 0
        for name, p in zip(names, paths):
            w, h = probe(p)[:2]
            f = _frames(p, W, H)
            parts.append(f)
            lines.append(f"{os.path.basename(name)}: {f.shape[0]} khung, giây {at / FPS:.2f} → {(at + f.shape[0]) / FPS:.2f}"
                         + ("" if (w, h) == (W, H) else f" (đổi cỡ từ {w}x{h})"))
            at += f.shape[0]
        out = torch.empty((at, H, W, 3), dtype=torch.float32)
        i = 0
        for f in parts:
            out[i:i + f.shape[0]] = torch.from_numpy(f.astype(np.float32)) / 255.0
            i += f.shape[0]
        if nhac == TIENG_DOAN:
            wf = [read_audio(p, 0.0, f.shape[0] / FPS)[0]["waveform"] for p, f in zip(paths, parts)]
            audio = {"waveform": torch.cat(wf, dim=-1), "sample_rate": 48000}
        else:
            import folder_paths
            audio, has = read_audio(folder_paths.get_annotated_filepath(nhac), nhac_bat_dau_giay, at / FPS)
            if not has:
                lines.append("Cảnh báo: clip gốc không có tiếng ở đoạn này")
        info = f"{len(parts)} đoạn · {W}x{H} · {at} khung = {at / FPS:.2f} s\n" + "\n".join(lines)
        print("[NPC Ghép đoạn] " + info.replace("\n", " | "))
        return (out, audio, info)
