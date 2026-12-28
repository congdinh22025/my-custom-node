"""NPC Nạp video động tác (theo giây).

Chọn đoạn video bằng giây (bắt đầu / kết thúc), node tự:
- đổi về 24 fps (hoặc fps bạn chọn),
- giữ đúng số frame của đoạn (node Tela tự bù), hoặc làm tròn xuống mốc H3 nhận (17*k + 5),
- báo các cú cắt cảnh tìm thấy trong clip để chia đoạn,
- tính cỡ khung theo đúng tỉ lệ video (sau khi cắt viền), theo số megapixel, chia hết cho 32,
- cắt tiếng đúng đoạn đó.
Chỉ đọc đúng đoạn đã chọn (không nạp cả clip dài vào RAM).
"""
import math
import os
import re
import subprocess

import numpy as np
import torch

from . import _ffmpeg_exe

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif")
CAT_MOC = "cắt về mốc H3"
GIU_DUNG = "giữ đúng đoạn"


def h3_frames(n):
    """Mốc 17k+5 lớn nhất mà không vượt n (tối thiểu 22)."""
    if n < 22:
        return 0
    return 17 * ((n - 5) // 17) + 5


def fit_size(w, h, megapixels, mult=32):
    s = math.sqrt(megapixels * 1e6 / float(w * h))
    W = max(mult, int(round(w * s / mult)) * mult)
    H = max(mult, int(round(h * s / mult)) * mult)
    return W, H


def probe(path):
    """(width, height, fps, duration) đọc từ dòng Stream của ffmpeg."""
    r = subprocess.run([_ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True)
    txt = r.stderr.decode("utf-8", errors="replace")
    dur = 0.0
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", txt)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    w = h = 0
    fps = 0.0
    for line in txt.splitlines():
        if "Video:" in line:
            ms = re.search(r",\s*(\d{2,5})x(\d{2,5})", line)
            if ms:
                w, h = int(ms.group(1)), int(ms.group(2))
            mf = re.search(r"([\d.]+)\s*fps", line)
            if mf:
                fps = float(mf.group(1))
            rot = re.search(r"rotation of (-?\d+)", txt)
            if rot and abs(int(rot.group(1))) in (90, 270):
                w, h = h, w
            break
    if not w:
        raise ValueError(f"Không đọc được video: {path}")
    return w, h, fps, dur


def plan(w, h, dur, start, end, fps, megapixels, top, bottom, left, right):
    cw, ch = w - left - right, h - top - bottom
    if cw < 64 or ch < 64:
        raise ValueError("Cắt viền quá nhiều, khung còn lại quá nhỏ")
    stop = dur if end <= 0 or end > dur else end
    if start >= stop:
        raise ValueError(f"Giây bắt đầu ({start}) phải nhỏ hơn giây kết thúc ({stop:.2f}); clip dài {dur:.2f} s")
    n = h3_frames(int(math.floor((stop - start) * fps + 1e-6)))
    if n == 0:
        raise ValueError("Đoạn chọn quá ngắn: cần ít nhất 22 frame (khoảng 0,9 s ở 24 fps)")
    W, H = fit_size(cw, ch, megapixels)
    return cw, ch, n, W, H


def read_segment(path, start, n, fps, crop, W, H):
    cw, ch, left, top = crop
    vf = (f"crop={cw}:{ch}:{left}:{top},fps={fps},"
          f"scale={W}:{H}:flags=lanczos:force_original_aspect_ratio=increase,crop={W}:{H}")
    cmd = [_ffmpeg_exe(), "-loglevel", "error", "-ss", f"{start:.3f}", "-i", path, "-an", "-vf", vf,
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg đọc video lỗi: " + r.stderr.decode(errors="replace")[:400])
    fsz = W * H * 3
    got = len(r.stdout) // fsz
    if got == 0:
        raise RuntimeError("Không đọc được frame nào trong đoạn đã chọn")
    arr = np.frombuffer(r.stdout[: got * fsz], dtype=np.uint8).reshape(got, H, W, 3)
    if got < n:  # thiếu vài frame cuối (clip kết thúc sớm): lặp frame cuối
        arr = np.concatenate([arr, np.repeat(arr[-1:], n - got, axis=0)], axis=0)
    return torch.from_numpy(arr.astype(np.float32) / 255.0), got


def read_exact(path, first, n, fps, crop, W, H):
    """Khung first .. first+n-1 của cả clip sau khi đổi về fps.

    Lưới khung tính từ giây 0 của clip nên các đoạn liền nhau ghép lại không hụt, không trùng khung."""
    cw, ch, left, top = crop
    sec = int(first // fps)  # giây chẵn luôn nằm đúng trên lưới khung
    vf = (f"crop={cw}:{ch}:{left}:{top},fps={fps}:start_time=0,trim=start_frame={first - sec * fps},setpts=PTS-STARTPTS,"
          f"scale={W}:{H}:flags=lanczos:force_original_aspect_ratio=increase,crop={W}:{H}")
    # passthrough: setpts làm mất thông tin fps, không có cờ này ffmpeg tự xuất 25 fps và chèn khung lặp
    cmd = [_ffmpeg_exe(), "-loglevel", "error", "-ss", str(sec), "-i", path, "-an", "-vf", vf,
           "-fps_mode", "passthrough", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg đọc video lỗi: " + r.stderr.decode(errors="replace")[:400])
    fsz = W * H * 3
    got = len(r.stdout) // fsz
    if got == 0:
        raise RuntimeError("Không đọc được frame nào trong đoạn đã chọn")
    arr = np.frombuffer(r.stdout[: got * fsz], dtype=np.uint8).reshape(got, H, W, 3)
    if got < n:
        arr = np.concatenate([arr, np.repeat(arr[-1:], n - got, axis=0)], axis=0)
    return torch.from_numpy(arr.astype(np.float32) / 255.0), got


_CUTS = {}


def find_cuts(path, fps, dur, limit=180.0):
    """Các khung bắt đầu shot mới (số khung theo fps), chỉ là gợi ý. None = clip quá dài hoặc lỗi."""
    if dur > limit:
        return None
    key = (path, os.path.getmtime(path), fps)
    if key not in _CUTS:
        r = subprocess.run([_ffmpeg_exe(), "-hide_banner", "-i", path, "-an", "-vf",
                            f"fps={fps}:start_time=0,scale=320:-2,select='gt(scene,0.2)',showinfo", "-f", "null", "-"],
                           capture_output=True)
        if r.returncode != 0:
            return None
        cuts = []
        for t in re.findall(r"pts_time:([\d.]+)", r.stderr.decode("utf-8", errors="replace")):
            k = int(round(float(t) * fps))
            if not cuts or k - cuts[-1] > fps // 4:
                cuts.append(k)
        _CUTS[key] = cuts
    return _CUTS[key]


def read_audio(path, start, seconds, sr=48000):
    sec = max(0, int(start) - 1)  # đọc sớm hơn rồi bỏ phần thừa, vì mấy chục ms đầu sau khi nhảy tới hay bị méo
    skip = int(round((start - sec) * sr))
    cmd = [_ffmpeg_exe(), "-loglevel", "error", "-ss", str(sec), "-i", path, "-t", f"{start - sec + seconds:.4f}",
           "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    r = subprocess.run(cmd, capture_output=True)
    pcm = np.frombuffer(r.stdout, dtype=np.float32) if r.returncode == 0 else np.zeros(0, np.float32)
    need = int(round(seconds * sr))
    pcm = pcm[: (pcm.size // 2) * 2].reshape(-1, 2)[skip:]
    has_audio = pcm.shape[0] > 0
    if pcm.shape[0] < need:
        pcm = np.concatenate([pcm, np.zeros((need - pcm.shape[0], 2), np.float32)])
    wav = torch.from_numpy(pcm[:need].T.copy())[None]
    return {"waveform": wav, "sample_rate": sr}, has_audio


def _input_videos():
    try:
        import folder_paths
        d = folder_paths.get_input_directory()
        return sorted(f for f in os.listdir(d) if f.lower().endswith(VIDEO_EXT) and os.path.isfile(os.path.join(d, f)))
    except Exception:
        return []


class NPCLoadGuideVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_input_videos() or ["(chưa có video trong input)"], {"video_upload": True}),
                "bat_dau_giay": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01,
                                           "tooltip": "Lấy từ giây này"}),
                "ket_thuc_giay": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01,
                                            "tooltip": "Lấy tới giây này. 0 = tới hết clip"}),
                "megapixel": ("FLOAT", {"default": 0.7, "min": 0.2, "max": 2.0, "step": 0.05,
                                        "tooltip": "Cỡ khung ra. 0,6–0,75 vừa 16 GB VRAM. Tỉ lệ khung giữ theo video"}),
                "fps": ("INT", {"default": 24, "min": 8, "max": 60, "tooltip": "H3 chạy 24 fps"}),
                "cat_tren_px": ("INT", {"default": 0, "min": 0, "max": 4000, "tooltip": "Bỏ bớt viền trên (pixel của video gốc)"}),
                "cat_duoi_px": ("INT", {"default": 0, "min": 0, "max": 4000, "tooltip": "Bỏ bớt viền dưới, ví dụ che logo, ô hình nhỏ"}),
                "cat_trai_px": ("INT", {"default": 0, "min": 0, "max": 4000}),
                "cat_phai_px": ("INT", {"default": 0, "min": 0, "max": 4000}),
            },
            "optional": {
                # mặc định là kiểu cũ để workflow đã lưu trước đây chạy y như trước
                "so_khung": ([CAT_MOC, GIU_DUNG], {"default": CAT_MOC, "tooltip":
                    "giữ đúng đoạn: lấy đủ khung từ giây bắt đầu tới giây kết thúc, node Tela tự bù khung rồi tự cắt lại; dùng khi chạy nhiều đoạn để ghép · "
                    "cắt về mốc H3: bỏ tối đa 16 khung cuối cho tròn 17k+5"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "frame_count", "width", "height", "info")
    FUNCTION = "load"
    CATEGORY = "tela/npc bridge"

    @classmethod
    def IS_CHANGED(cls, video, **kw):
        try:
            import folder_paths
            p = folder_paths.get_annotated_filepath(video)
            return f"{os.path.getmtime(p)}_{sorted(kw.items())}"
        except Exception:
            return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, video, **kw):
        try:
            import folder_paths
            if not folder_paths.exists_annotated_filepath(video):
                return f"Không thấy video: {video}"
        except Exception:
            pass
        return True

    def load(self, video, bat_dau_giay, ket_thuc_giay, megapixel, fps, cat_tren_px, cat_duoi_px, cat_trai_px, cat_phai_px,
             so_khung=CAT_MOC):
        import folder_paths
        path = folder_paths.get_annotated_filepath(video)
        w, h, src_fps, dur = probe(path)
        cw, ch, n, W, H = plan(w, h, dur, bat_dau_giay, ket_thuc_giay, fps, megapixel,
                               cat_tren_px, cat_duoi_px, cat_trai_px, cat_phai_px)
        crop = (cw, ch, cat_trai_px, cat_tren_px)
        if so_khung == GIU_DUNG:
            stop = dur if ket_thuc_giay <= 0 or ket_thuc_giay > dur else ket_thuc_giay
            first = int(round(bat_dau_giay * fps))
            n = int(round(stop * fps)) - first
            images, got = read_exact(path, first, n, fps, crop, W, H)
            if ket_thuc_giay <= 0 or ket_thuc_giay >= dur:  # tới hết clip: theo số khung có thật
                n, images = got, images[:got]
            bat_dau_giay = first / float(fps)
        else:
            images, got = read_segment(path, bat_dau_giay, n, fps, crop, W, H)
        secs = n / float(fps)
        audio, has_audio = read_audio(path, bat_dau_giay, secs)
        info = (f"{n} frame = {secs:.2f} s (giây {bat_dau_giay:.2f} → {bat_dau_giay + secs:.2f}) · khung ra {W}x{H} "
                f"({W * H / 1e6:.2f} MP)\nVideo gốc {w}x{h}, {src_fps:g} fps, dài {dur:.2f} s"
                + (f" · cắt viền còn {cw}x{ch}" if (cw, ch) != (w, h) else "")
                + ("" if has_audio else " · không có tiếng")
                + (f"\nCảnh báo: clip hết sớm, lặp {n - got} frame cuối" if got < n else ""))
        cuts = find_cuts(path, fps, dur)
        if cuts is not None:
            a = int(round(bat_dau_giay * fps))
            inside = [f"{(k - a) / fps:.2f}" for k in cuts if a < k < a + n]
            info += ("\nCú cắt trong cả clip (gợi ý, giây): " + (" · ".join(f"{k / fps:.2f}" for k in cuts) or "không thấy")
                     + "\nCú cắt trong đoạn này, tính từ đầu đoạn: " + (" · ".join(inside) or "không có"))
        print("[NPC Nạp video] " + info.replace("\n", " | "))
        return (images, audio, n, W, H, info)
