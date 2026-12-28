"""NPC Tela Render (CLI): run `tela render` as a subprocess from ComfyUI.

Unlike the official tela-comfyui nodes (which talk to one `tela serve` process with a fixed
checkpoint/LoRA preset), this node starts a fresh `tela render` per run, so every stage of a
workflow can use its own checkpoint and LoRA stack (LoRA swap, Viggle Remake, face refine).
ComfyUI's own models are unloaded first so Tela gets the whole GPU.
"""
import math
import os
import subprocess
import time
import wave

import numpy as np
import torch

from . import _frames_to_mp4, _images_u8, _mask_u8, _temp_dir, _ffmpeg_exe
from . import segments as seg

MODES = ["lora_swap", "viggle_remake", "face_refine", "custom"]

DEFAULTS = {
    # "a|b": dùng a, máy không có a thì dùng b. Bộ v3 + fusion 0.8 thắng v1.3 + pika ở test 21/12 (mặt nét hơn, vẫn xoay đủ vòng)
    "lora_swap": {
        "checkpoint": "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors|Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors",
        "loras": "h3 video/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors:0.8|h3 video/pika_h3_flex_turbo_8step_hd_ref2va.safetensors:0.8\n"
                 "h3 video/h3_character_swap_v1.5.safetensors:1.0",
        "steps": 8,
    },
    "viggle_remake": {
        "checkpoint": "viggle_remake_swap_pruned_int8_convrot.safetensors",
        "loras": "",
        "steps": 0,  # preset knots (6 steps)
    },
    # face refine mới test với v1.3 + pika; máy chỉ có bộ mới thì lùi sang v3 + fusion
    "face_refine": {
        "checkpoint": "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors|Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
        "loras": "h3 video/pika_h3_flex_turbo_8step_hd_ref2va.safetensors:1.0|h3 video/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors:1.0\n"
                 "h3 video/SS_FaceSwap_MiniMax_H3_REF2VA.safetensors:1.0",
        "steps": 6,
    },
    "custom": {"checkpoint": "", "loras": "", "steps": 8},
}


def _models_dir():
    try:
        import folder_paths
        return folder_paths.models_dir
    except Exception:
        return ""


TELA_VERSION = "0.5.23"
HUONG_DAN_CAI = ("Chưa cài Tela. Cách cài: chạy file Cai-NPC-MotionSwap.bat đi kèm workflow (đặt trong thư mục "
                 "ComfyUI-Easy-Install), hoặc tải tela-windows-x86_64-cu134.zip (driver NVIDIA 580 trở lên; driver cũ hơn "
                 "dùng bản cu128) bản v%s ở https://github.com/sfumato-ai/tela/releases rồi giải nén vào "
                 "ComfyUI-Easy-Install\\tela, sao cho có file tela\\bin\\tela.exe. Cài xong khởi động lại ComfyUI." % TELA_VERSION)


def _ez_root():
    """Thư mục ComfyUI-Easy-Install (chứa ComfyUI và python_embeded), hoặc thư mục cha của ComfyUI."""
    try:
        import folder_paths
        return os.path.dirname(os.path.abspath(folder_paths.base_path))
    except Exception:
        return ""


def _exe_in(d):
    if not d:
        return None
    d = d.strip().strip('"')
    for p in (os.path.join(d, "bin", "tela.exe"), os.path.join(d, "tela.exe"), d):
        if os.path.isfile(p) and os.path.basename(p).lower() in ("tela.exe", "tela"):
            return p
    return None


def find_tela(tela_dir=""):
    """Tìm tela.exe: ô tela_dir, thư mục tela trong EZ, chỗ bộ cài chính chủ đặt (%LOCALAPPDATA%\\tela), rồi PATH."""
    import shutil
    root = _ez_root()
    places = [tela_dir, os.path.join(root, "tela"), os.path.join(root, "ComfyUI", "tela"),
              os.path.join(os.environ.get("LOCALAPPDATA", ""), "tela")]
    for d in places:
        exe = _exe_in(d)
        if exe:
            return exe
    w = shutil.which("tela")
    return w


def _resolve(kind, name):
    """Đường dẫn đầy đủ của model trong thư mục ComfyUI, khớp cả khi nằm ở thư mục con khác (vd loras\\h3 video)."""
    name = name.strip().replace("\\", "/")
    if os.path.isabs(name) and os.path.exists(name):
        return name
    try:
        import folder_paths
        p = folder_paths.get_full_path(kind, name) or folder_paths.get_full_path(kind, name.replace("/", "\\"))
        if not p:
            base = os.path.basename(name).lower()
            hit = [n for n in folder_paths.get_filename_list(kind) if os.path.basename(n.replace("\\", "/")).lower() == base]
            if hit:
                p = folder_paths.get_full_path(kind, hit[0])
        if p:
            return p.replace("\\", "/")
    except Exception:
        pass
    return None


def _lora_path(name):
    p = _resolve("loras", name)
    if not p:
        raise FileNotFoundError(f"Không thấy LoRA: {os.path.basename(name)}. Đặt file vào ComfyUI/models/loras (thư mục con nào cũng được)")
    return p


def _file_list(kind, pred=None):
    try:
        import folder_paths
        names = folder_paths.get_filename_list(kind)
    except Exception:
        names = []
    return sorted(n for n in names if pred is None or pred(n))


def _ckpt_path(name):
    p = _resolve("diffusion_models", name) or _resolve("checkpoints", name)
    if not p:
        raise FileNotFoundError(f"Không thấy model: {os.path.basename(name)}. Đặt file vào ComfyUI/models/diffusion_models")
    return p


def _te_list():
    """Text encoder H3 có trên máy, bản chạy được mọi card đứng trước."""
    names = _file_list("text_encoders", lambda n: "minimax_h3" in n.lower())
    rank = lambda n: (0 if "int8" in n else 1 if "int4" in n else 2 if "nvfp4" in n else 3, n)
    return sorted(names, key=rank) or ["qwen3vl_32b_minimax_h3_int8_convrot.safetensors"]


def _first_found(kinds, spec):
    """spec "a|b|c": tên đầu tiên có trên máy; không có cái nào thì trả tên đầu (để báo thiếu đúng file nên tải)."""
    alts = [a.strip() for a in spec.split("|") if a.strip()]
    for a in alts:
        if any(_resolve(k, a.rsplit(":", 1)[0] if ":" in os.path.basename(a) else a) for k in kinds):
            return a
    return alts[0] if alts else ""


def _default_lora(mode, i):
    items = [l for l in DEFAULTS[mode]["loras"].splitlines() if l.strip()]
    if i >= len(items):
        return None
    name, st = _first_found(("loras",), items[i]).rsplit(":", 1)
    return name, float(st)


def _parse_loras(text):
    out = []
    for line in text.replace(",", "\n").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(":", 1)
        name, strength = (parts[0], parts[1]) if len(parts) == 2 and _is_float(parts[1]) else (line, "1.0")
        out.append(f"{_lora_path(name)}:{float(strength)}:fold")
    return out


def _is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _save_png(image, tag):
    from PIL import Image
    arr = _images_u8(image)[0]
    path = os.path.join(_temp_dir(), f"{tag}_{int(time.time() * 1000)}.png")
    Image.fromarray(arr).save(path)
    return path


def _write_wav(audio, tag):
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    a = wf[0].detach().cpu().float().numpy() if hasattr(wf, "detach") else np.asarray(wf)[0]
    a = np.clip(a.T, -1.0, 1.0)  # [N, C]
    path = os.path.join(_temp_dir(), f"{tag}_{int(time.time() * 1000)}.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a * 32767.0).astype(np.int16).tobytes())
    return path


def _mux(video, wav, tag):
    path = os.path.join(_temp_dir(), f"{tag}_{int(time.time() * 1000)}.mp4")
    cmd = [_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", path]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg mux failed: " + r.stderr.decode(errors="replace")[:400])
    return path


def _read_video(path):
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24")
    meta = next(gen)
    w, h = meta["size"]
    frames = [np.frombuffer(f, dtype=np.uint8).reshape(h, w, 3) for f in gen]
    img = torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)
    sr = 48000
    r = subprocess.run([_ffmpeg_exe(), "-loglevel", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2",
                        "-ar", str(sr), "-"], capture_output=True)
    pcm = np.frombuffer(r.stdout, dtype=np.float32) if r.returncode == 0 else np.zeros(0, np.float32)
    if pcm.size < 2:
        pcm = np.zeros(int(sr * len(frames) / 24.0) * 2, np.float32)
    wav = torch.from_numpy(pcm.reshape(-1, 2).T.copy())[None]
    return img, {"waveform": wav, "sample_rate": sr}


def _unload_comfy():
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception as e:
        print("[NPC Tela CLI] unload warning:", e)


def _keep_inside_mask(images, canvas_u8, mask_u8, skip=8, blend=24):
    """face_refine: Tela hay vẽ vệt màu rực ở vành ngoài mask (phần mask_grow nới thêm), lộ thành viền khi dán lại.
    Chỉ giữ phần vẽ mới nằm trong mask gốc, trộn mềm về hình gốc từ mép mask vào trong; ngoài mask trả lại hình gốc."""
    from scipy.ndimage import distance_transform_edt
    out = images.clone()
    n = min(images.shape[0], canvas_u8.shape[0], mask_u8.shape[0])
    for i in range(n):
        d = distance_transform_edt(mask_u8[i] > 127)
        # mặt nhỏ: thu hẹp dải trộn để giữa mặt vẫn là hình mới
        k = min(1.0, float(d.max()) * 0.4 / (skip + blend))
        if k > 0:
            a = np.clip((d - skip * k) / (blend * k), 0.0, 1.0)
            a = a * a * (3.0 - 2.0 * a)
        else:
            a = np.zeros_like(d)
        a = torch.from_numpy(a.astype(np.float32))[..., None]
        base = torch.from_numpy(canvas_u8[i].astype(np.float32) / 255.0)
        out[i] = images[i] * a + base * (1.0 - a)
    return out


HAI_TANG = {"tắt": 0.0, "1.0 MP": 1.0, "1.5 MP": 1.5}
# cùng một file, tên ở repo gốc và tên ở repo khác
LATENT_UPSCALER = ("minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors|"
                   "minimax_h3_latent_upscaler_3d_fp16_V2.safetensors")


def _upscaler_path():
    for name in LATENT_UPSCALER.split("|"):
        p = _resolve("latent_upscale_models", name)
        if p:
            return p
    raise FileNotFoundError("Chế độ 2 tầng cần model %s. Tải ở https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler "
                            "(thư mục minimax_h3_latent_upscaler_3d_conv_v1), đặt vào ComfyUI/models/latent_upscale_models. "
                            "Hoặc chỉnh ô hai_tang về 'tắt'." % LATENT_UPSCALER.split("|")[0])


def _big_size(w, h, mp):
    """Cỡ tầng 2: gần đúng số megapixel và tỉ lệ khung, hai cạnh chia hết cho 32."""
    area = mp * 1024 * 1024
    best = None
    for hh in range(256, 2561, 32):
        ww = max(256, int(round(hh * w / h / 32.0)) * 32)
        err = 4 * abs(math.log((ww / hh) / (w / h))) + abs(math.log(ww * hh / area))
        if best is None or err < best[0]:
            best = (err, ww, hh)
    return best[1], best[2]


class NPCTelaRenderCLI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (MODES, {"default": "lora_swap", "tooltip": "lora_swap: H3 Ref2VA + LoRA swap v1.5 · viggle_remake: model Viggle Remake · face_refine: vẽ lại mặt (canvas + mask) · custom: tự điền"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "checkpoint": (["auto"] + _file_list("diffusion_models", lambda n: n.endswith(".safetensors")),
                               {"default": "auto", "tooltip": "auto = model mặc định của mode (lora_swap: Singularity v3, thiếu thì v1.3 · face_refine: v1.3, thiếu thì v3 · viggle_remake: Viggle Remake)"}),
                **{k: v for i in range(1, 5) for k, v in (
                    (f"lora_{i}", (["auto", "none"] + _file_list("loras", lambda n: n.endswith(".safetensors")),
                                   {"default": "auto", "tooltip": "auto = LoRA mặc định thứ %d của mode · none = bỏ ô này" % i})),
                    (f"strength_{i}", ("FLOAT", {"default": 1.0, "min": -4.0, "max": 8.0, "step": 0.05})),
                )},
                "size": ("STRING", {"default": "auto", "tooltip": "auto = cỡ video dẫn (hoặc canvas). Hoặc WxH / 0.9mp"}),
                "frames": ("INT", {"default": 0, "min": 0, "max": 2000, "tooltip": "0 = bằng số frame video dẫn"}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100, "tooltip": "0 = mặc định của mode"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF, "control_after_generate": "fixed"}),
                "ref_tokens": (["pcrg", "full", "codec"], {"default": "pcrg", "tooltip": "pcrg: cắt token video dẫn, nhanh ~2x · full: giữ hết · codec: cần bản Tela tự build"}),
                "sheet_size": ("STRING", {"default": "0.92mp", "tooltip": "Cỡ ảnh nhân vật gửi vào Tela (face_refine bỏ qua ô này)"}),
                "audio": (["auto", "forced", "generate", "none"], {"default": "auto", "tooltip": "auto: giữ tiếng video dẫn (forced), face_refine thì none"}),
                "tela_dir": ("STRING", {"default": "", "tooltip": "Để trống = tự tìm (thư mục tela trong ComfyUI-Easy-Install, %LOCALAPPDATA%\\tela, PATH). Hoặc gõ thư mục chứa bin\\tela.exe"}),
                "tela_models": ("STRING", {"default": "", "tooltip": "Để trống = chỉ dùng model trong ComfyUI/models. Hoặc gõ thêm một thư mục model riêng của Tela"}),
                "text_encoder": (_te_list(), {"default": _te_list()[0], "tooltip": "Bộ đọc prompt của H3. int8_convrot (27 GB) hoặc int4 (14,7 GB) chạy mọi card RTX 30/40/50; nvfp4 chỉ chạy RTX 50"}),
                "extra_args": ("STRING", {"multiline": True, "default": "", "tooltip": "Cờ tela render thêm, mỗi dòng một cờ, ví dụ --spark on"}),
            },
            "optional": {
                "guide_video": ("IMAGE", {"tooltip": "Video động tác (frames 24 fps)"}),
                "guide_audio": ("AUDIO",),
                "sheet_1": ("IMAGE", {"tooltip": "<Picture 1>"}),
                "sheet_2": ("IMAGE", {"tooltip": "<Picture 2>"}),
                "sheet_3": ("IMAGE", {"tooltip": "<Picture 3>"}),
                "sheet_4": ("IMAGE", {"tooltip": "<Picture 4>"}),
                "keyframe": ("IMAGE", {"tooltip": "Viggle: ảnh neo = một khung của video dẫn đã vẽ lại thành nhân vật mới, ghim ở khung ghi trong ô anh_neo_o_frame. Trong prompt nó là <Picture> đứng sau các sheet (không bắt buộc)"}),
                "canvas": ("IMAGE", {"tooltip": "face_refine: video cần sửa"}),
                "mask": ("MASK", {"tooltip": "face_refine: vùng sửa (trắng)"}),
                "mask_grow": ("INT", {"default": 36, "min": 0, "max": 256}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05}),
                "canvas_as_ref_size": ("STRING", {"default": "0.636mp", "tooltip": "face_refine: gửi canvas làm video tham chiếu ở cỡ này (để trống = không gửi)"}),
                "doan_toi_da_giay": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 60.0, "step": 0.5, "tooltip": "Video dẫn dài hơn số giây này thì tự chia đoạn gối nhau, chạy lần lượt rồi nối lại (một lượt 14-15 giây có khi lệch động tác). 0 = không chia. Face refine bỏ qua ô này"}),
                "anh_neo_o_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Viggle: ảnh neo được vẽ từ khung số mấy của video dẫn (đếm từ 0, 24 fps; giây x 24). Clip chia đoạn thì tự đổi sang số khung của từng đoạn; đoạn không chứa khung này dùng ảnh neo làm tham chiếu thường"}),
                # để cuối danh sách: workflow cũ nối dây theo số thứ tự ngõ vào, chèn giữa sẽ xô dây
                "sheet_5": ("IMAGE", {"tooltip": "<Picture 5> (đếm theo các sheet đang bật)"}),
                # thêm ảnh neo ghim giữa clip (21/12); để cuối cho workflow cũ không xô ô
                "keyframe_2": ("IMAGE", {"tooltip": "Viggle: ảnh neo thứ 2, ghim ở khung anh_neo_2_o_frame. Trong prompt đứng sau ảnh neo 1"}),
                "anh_neo_2_o_frame": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "Khung ghim ảnh neo 2 (giây x 24). -1 = chỉ tham chiếu, không ghim"}),
                "keyframe_3": ("IMAGE", {"tooltip": "Viggle: ảnh neo thứ 3, ghim ở khung anh_neo_3_o_frame. Trong prompt đứng sau ảnh neo 2"}),
                "anh_neo_3_o_frame": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "Khung ghim ảnh neo 3 (giây x 24). -1 = chỉ tham chiếu, không ghim"}),
                # render 2 tầng (22/12); để cuối cho workflow cũ không xô ô
                "hai_tang": (list(HAI_TANG), {"default": "tắt", "tooltip": "Render 2 tầng kiểu SelfLift: dựng ở cỡ video dẫn, phóng latent rồi vẽ thêm 2 bước cuối ở cỡ lớn. Hợp cảnh toàn, cảnh nhiều người (mặt nhỏ bị nhòe). Lâu hơn khoảng 1,5 lần. Cần model minimax_h3_latent_upscaler_3d. Face refine bỏ qua ô này"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kw):
        # Không để ComfyUI chặn tên model/LoRA không có trong danh sách (workflow từ máy khác, thư mục con khác):
        # node tự tìm theo tên file lúc chạy và báo lỗi tiếng Việt nếu thiếu.
        return True

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "video_path", "info")
    FUNCTION = "render"
    CATEGORY = "tela/npc bridge"

    def render(self, doan_toi_da_giay=0.0, **kw):
        guide = kw.get("guide_video")
        if guide is None or kw.get("canvas") is not None or kw.get("mode") == "face_refine":
            return self._render_fit(**kw)
        total = min(int(guide.shape[0]), kw.get("frames") or int(guide.shape[0]))
        plan = seg.plan_segments(total, float(doan_toi_da_giay))
        if len(plan) == 1:
            return self._render_fit(**kw)

        t0 = time.time()
        g_audio = kw.get("guide_audio")
        print("[NPC Tela CLI] chia %d đoạn: %s" % (len(plan), " · ".join(
            f"giây {s / 24:.2f}-{(s + n) / 24:.2f}" for s, n in plan)))
        try:
            from comfy.utils import ProgressBar
            bar = ProgressBar(len(plan))
        except Exception:
            bar = None
        guide_u8 = _images_u8(guide[:total])
        out, parts, seams, notes = None, [], [], []
        for i, (start, n) in enumerate(plan):
            print(f"[NPC Tela CLI] === đoạn {i + 1}/{len(plan)} ===")
            k = dict(kw, frames=n, guide_video=guide[start:start + n], guide_audio=seg.slice_audio(g_audio, start, n))
            for key in ("anh_neo_o_frame", "anh_neo_2_o_frame", "anh_neo_3_o_frame"):
                pos = int(kw.get(key, 0 if key == "anh_neo_o_frame" else -1))
                k[key] = pos - start if start <= pos < start + n else -1  # -1: chỉ tham chiếu, không ghim
            images, aud, path, info = self._render_one(**k)
            frames_u8 = _images_u8(images)[:n]
            parts.append(aud)
            if out is None:
                out = frames_u8
            else:
                out, seam, note = seg.join(out, frames_u8, start, guide_u8)
                seams.append(seam)
                notes.append(note)
                print(f"[NPC Tela CLI] {note}")
            notes.append(f"đoạn {i + 1}: {path}")
            if bar is not None:
                bar.update(1)
        if g_audio is not None and kw.get("audio") in ("auto", "forced"):
            audio_out = seg.slice_audio(g_audio, 0, out.shape[0])
        else:
            audio_out = seg.join_audio(parts, seams, [s for s, _ in plan], out.shape[0])
        video = _mux(_frames_to_mp4(out, 24, 14, "npc_joined"), _write_wav(audio_out, "npc_joined"), "npc_joineda")
        info = (f"{kw.get('mode')} · {len(plan)} đoạn · {out.shape[2]}x{out.shape[1]} · {out.shape[0]} frames · "
                f"{time.time() - t0:.0f} s\n" + "\n".join(notes))
        print("[NPC Tela CLI] " + info)
        return (torch.from_numpy(out.astype(np.float32) / 255.0), audio_out, video, info)

    def _render_fit(self, **kw):
        """Video vào không đúng mốc 17k+5: lặp khung cuối cho đủ mốc, chạy, rồi cắt kết quả về đúng số khung thật."""
        src = kw.get("canvas") if kw.get("canvas") is not None else kw.get("guide_video")
        real = 0 if src is None else int(src.shape[0])
        n = seg.up_frames(real) if real else 0
        if kw.get("frames") or n == real:
            return self._render_one(**kw)
        k = dict(kw)
        for name in ("guide_video", "canvas", "mask"):
            t = k.get(name)
            if t is not None and 1 < t.shape[0] < n:
                k[name] = torch.cat([t, t[-1:].expand(n - t.shape[0], *t.shape[1:])], dim=0)
        a = k.get("guide_audio")
        if a is not None:
            wf, sr = a["waveform"], int(a["sample_rate"])
            short = int(round(n / 24.0 * sr)) - wf.shape[-1]
            if short > 0:
                k["guide_audio"] = {"waveform": torch.nn.functional.pad(wf, (0, short)), "sample_rate": sr}
        print(f"[NPC Tela CLI] {real} khung, bù {n - real} khung cuối cho đủ mốc {n}; kết quả sẽ cắt lại còn {real}")
        images, audio_out, path, info = self._render_one(**k)
        images, audio_out = images[:real], seg.slice_audio(audio_out, 0, real)
        path = _mux(_frames_to_mp4(_images_u8(images), 24, 14, "npc_trim"), _write_wav(audio_out, "npc_trim"), "npc_trima")
        return (images, audio_out, path, info + f"\nđã bỏ {n - real} khung bù, còn {real} khung")

    def _render_one(self, mode, prompt, checkpoint, size, frames, steps, seed, ref_tokens, sheet_size, audio,
               tela_dir, tela_models, text_encoder, extra_args, lora_1="auto", strength_1=1.0, lora_2="auto",
               strength_2=1.0, lora_3="auto", strength_3=1.0, lora_4="auto", strength_4=1.0, guide_video=None, guide_audio=None,
               sheet_1=None, sheet_2=None, sheet_3=None, sheet_4=None, keyframe=None, canvas=None, mask=None,
               mask_grow=36, denoise=1.0, canvas_as_ref_size="0.636mp", anh_neo_o_frame=0, sheet_5=None,
               keyframe_2=None, anh_neo_2_o_frame=-1, keyframe_3=None, anh_neo_3_o_frame=-1, hai_tang="tắt"):
        mp2 = 0.0 if mode == "face_refine" or canvas is not None else HAI_TANG.get(hai_tang, 0.0)
        if mp2 and mode == "viggle_remake":
            raise ValueError("Chế độ 2 tầng chỉ chạy với nhóm 1A (LoRA swap). Chỉnh ô hai_tang của node Viggle về 'tắt'.")
        up_model = _upscaler_path() if mp2 else ""
        d = DEFAULTS[mode]
        name = _first_found(("diffusion_models", "checkpoints"), d["checkpoint"]) if checkpoint in ("", "auto") else checkpoint
        own_models = tela_models.strip() and os.path.isdir(tela_models.strip())
        ckpt = (_resolve("diffusion_models", name) or _resolve("checkpoints", name) or (name if own_models else None)) if name else ""
        if name and not ckpt:
            ckpt = _ckpt_path(name)  # báo lỗi thiếu model bằng tiếng Việt
        lora_lines = []
        for i, (name, st) in enumerate(((lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3), (lora_4, strength_4))):
            if name == "auto":
                dl = _default_lora(mode, i)
                if dl:
                    lora_lines.append(f"{dl[0]}:{dl[1] * st}")
            elif name and name != "none":
                lora_lines.append(f"{name}:{st}")
        lora_text = "\n".join(lora_lines)
        n_steps = steps or d["steps"]
        if not prompt.strip():
            raise ValueError("NPC Tela CLI: prompt trống")
        if not ckpt:
            raise ValueError("NPC Tela CLI: chưa điền checkpoint")

        exe = find_tela(tela_dir)
        if not exe:
            raise FileNotFoundError(HUONG_DAN_CAI)
        import shutil
        bindir = os.path.dirname(exe)
        if not (os.path.isfile(os.path.join(bindir, "ffmpeg.exe")) or os.environ.get("TELA_FFMPEG") or shutil.which("ffmpeg")):
            raise FileNotFoundError("Tela cần ffmpeg.exe và ffprobe.exe để đọc, ghi video. Chạy lại Cai-NPC-MotionSwap.bat, "
                                    "hoặc chép ffmpeg.exe và ffprobe.exe vào " + bindir)
        te = _resolve("text_encoders", text_encoder)
        if not te:
            raise FileNotFoundError(f"Không thấy text encoder: {text_encoder}. Đặt file vào ComfyUI/models/text_encoders")

        tag = f"npc_{mode}"
        pf = os.path.join(_temp_dir(), f"{tag}_prompt_{int(time.time() * 1000)}.txt")
        with open(pf, "w", encoding="utf-8") as f:
            f.write(prompt)

        args = [exe, "render"]
        if mode == "viggle_remake":
            args += ["--preset", "viggle-remake"]
        # đường dẫn đầy đủ: text encoder nằm ở thư mục khai báo trong extra_model_paths.yaml vẫn chạy (thử 21/12)
        args += ["--checkpoint", ckpt, "--text-encoder", te]
        for l in _parse_loras(lora_text):
            args += ["--lora", l]

        sheets = [s for s in (sheet_1, sheet_2, sheet_3, sheet_4, sheet_5) if s is not None]
        guide_path, n_guide, wh = None, 0, None
        if guide_video is not None:
            gu8 = _images_u8(guide_video)
            n_guide, wh = gu8.shape[0], (gu8.shape[2], gu8.shape[1])
            guide_path = _frames_to_mp4(gu8, 24, 10, f"{tag}_guide")
            if guide_audio is not None:
                guide_path = _mux(guide_path, _write_wav(guide_audio, f"{tag}_gaudio"), f"{tag}_guidea")

        canvas_path = None
        if mode == "face_refine" or canvas is not None:
            if canvas is None or mask is None:
                raise ValueError("face_refine cần canvas và mask")
            cu8 = _images_u8(canvas)
            mu8 = _mask_u8(mask)
            if mu8.shape[1:3] != cu8.shape[1:3]:
                raise ValueError(f"mask {mu8.shape[1:3]} khác cỡ canvas {cu8.shape[1:3]}")
            n_guide, wh = cu8.shape[0], (cu8.shape[2], cu8.shape[1])
            canvas_path = _frames_to_mp4(cu8, 24, 10, f"{tag}_canvas")
            mask_path = _frames_to_mp4(mu8, 24, 10, f"{tag}_mask")

        pins = []
        if mode == "viggle_remake":
            if guide_path is None or not (sheets or keyframe is not None):
                raise ValueError("viggle_remake cần guide_video và ít nhất 1 sheet hoặc ảnh neo")
            keys = [(kf, int(p)) for kf, p in ((keyframe, anh_neo_o_frame), (keyframe_2, anh_neo_2_o_frame),
                                                 (keyframe_3, anh_neo_3_o_frame)) if kf is not None]
            for j, (_, p) in enumerate(keys):
                if p >= (frames or n_guide):
                    raise ValueError(f"ảnh neo {j + 1}: ghim ở khung {p} vượt quá độ dài video ({frames or n_guide} khung)")
            gsz = f"{wh[0] * wh[1] / 1e6:.3f}mp"
            args += ["--ref", f"{guide_path}:{gsz}"]
            for i, s in enumerate(sheets):
                args += ["--ref", _save_png(s, f"{tag}_sheet{i + 1}")]
                pins.append("none")
            for j, (kf, p) in enumerate(keys):
                args += ["--ref", _save_png(kf, f"{tag}_key{j + 1}")]
                pins.append(str(p) if p >= 0 else "none")
            if any(p != "none" for p in pins):
                args += ["--pins", ",".join(pins)]
        else:
            # face_refine: để Tela tự chọn cỡ ảnh mặt mẫu; ép 0.92mp lên ảnh mặt nhỏ làm vệt đen vắt qua mặt (test 17/12)
            sz = "" if mode == "face_refine" or not sheet_size.strip() else ":" + sheet_size.strip()
            for i, s in enumerate(sheets):
                args += ["--ref", f"{_save_png(s, f'{tag}_sheet{i + 1}')}{sz}"]
            if guide_path is not None:
                args += ["--ref", guide_path]
            if canvas_path is not None and canvas_as_ref_size.strip():
                args += ["--ref", f"{canvas_path}:{canvas_as_ref_size.strip()}"]
            if ref_tokens != "full" and (guide_path is not None or canvas_path is not None):
                args += ["--ref-tokens", ref_tokens]

        if canvas_path is not None:
            m = mask_path + (f":grow={mask_grow}" if mask_grow > 0 else "")
            args += ["--canvas", canvas_path, "--mask", m, "--denoise", str(denoise)]

        if size.strip() in ("", "auto"):
            if wh is None:
                raise ValueError("size=auto cần guide_video hoặc canvas")
            size_s = f"{wh[0]}x{wh[1]}"
        else:
            size_s = size.strip()
        args += ["--size", size_s]
        n_frames = frames or n_guide
        if n_frames:
            args += ["--frames", str(n_frames)]

        aud = audio
        if aud == "auto":
            aud = "none" if mode == "face_refine" else ("forced" if guide_path and guide_audio is not None else "generate")
        args += ["--audio", aud]
        if mode != "viggle_remake":
            args += ["--sampler", "euler", "--cfg", "1.0"]
        if n_steps:
            args += ["--steps", str(n_steps)]
        if mp2 and wh is not None:
            bw, bh = _big_size(wh[0], wh[1], mp2)
            if bw * bh > wh[0] * wh[1] * 1.15:
                # 2 bước cuối vẽ ở cỡ lớn (test 22/12: 6+2 bước, 1152x640 -> 1664x928)
                args += ["--latent-upscaler", f"{up_model}:{max(1, n_steps - 2)}+2:size={bw}x{bh}"]
                size_s = f"{size_s} → {bw}x{bh} (2 tầng)"
            else:
                print(f"[NPC Tela CLI] bỏ qua 2 tầng: video dẫn {wh[0]}x{wh[1]} đã gần bằng cỡ {hai_tang}")
        args += ["--seed", str(seed), "--prompt", "@" + pf]
        for line in extra_args.splitlines():
            line = line.strip()
            if line:
                args += line.split(" ", 1) if line.startswith("--") else [line]

        out = os.path.join(_temp_dir(), f"{tag}_out_{int(time.time() * 1000)}.mp4")
        args += ["-o", out]

        env = dict(os.environ)
        comfy_models = _models_dir().replace("\\", "/")
        own = tela_models.strip()
        env["TELA_MODELS"] = own if own and os.path.isdir(own) else comfy_models
        if comfy_models:
            env["COMFYUI_MODELS"] = comfy_models
        # VAE H3 chỉ có ở thư mục khai báo trong extra_model_paths.yaml: cho Tela đọc thư mục models chứa nó
        vae = _resolve("vae", "minimax_h3_video_vae_int8_convrot.safetensors")
        if vae and "/vae/" in vae:
            vroot = vae[:vae.rindex("/vae/")]
            if not os.path.isfile(os.path.join(env["TELA_MODELS"], "vae", os.path.basename(vae))):
                env["COMFYUI_MODELS"] = vroot
        # bộ đệm Tela (prompt đã mã hóa, phần tràn RAM) đặt cạnh Tela; bản cài ở ổ C thì đặt trong thư mục EZ
        if own and os.path.isdir(own):
            root = os.path.dirname(own.rstrip("/\\"))
        else:
            root = os.path.dirname(os.path.dirname(exe))
            local = os.environ.get("LOCALAPPDATA", "")
            if not root or (local and os.path.abspath(root).lower().startswith(os.path.abspath(local).lower())) or not _ez_root():
                root = os.path.join(_ez_root() or _temp_dir(), "tela")
        env.setdefault("TELA_CACHE", os.path.join(root, "cache"))
        env.setdefault("TELA_SPILL_DIR", os.path.join(root, "cache", "spill"))
        env["TELA_OUTPUT_DIR"] = _temp_dir()
        for k in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)

        _unload_comfy()
        print("[NPC Tela CLI] " + " ".join(f'"{a}"' if " " in a else a for a in args))
        t0 = time.time()
        # thư mục làm việc = thư mục cài Tela (thư mục cha của bin); ô tela_dir để trống thì cwd="" làm Windows báo WinError 123
        proc = subprocess.Popen(args, cwd=os.path.dirname(os.path.dirname(exe)), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        tail, summary = [], ""
        try:
            import comfy.model_management as mm
        except Exception:
            mm = None
        # Đọc log ở luồng riêng để nút Cancel của ComfyUI dừng được Tela kể cả lúc Tela im lặng (đang lấy mẫu)
        import queue as _q
        import threading
        lines = _q.Queue()

        def _pump():
            for raw in iter(proc.stdout.readline, b""):
                lines.put(raw)
            lines.put(None)

        threading.Thread(target=_pump, daemon=True).start()
        while True:
            try:
                raw = lines.get(timeout=0.5)
            except _q.Empty:
                raw = b""
            if raw is None:
                break
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                print("[tela] " + line)
                tail = (tail + [line])[-40:]
                if "render ·" in line:
                    summary = line.strip()
            if mm is not None and getattr(mm, "processing_interrupted", lambda: False)():
                proc.kill()
                proc.wait()
                mm.throw_exception_if_processing_interrupted()
        proc.wait()
        if proc.returncode != 0 or not os.path.exists(out):
            hint = ""
            if any("comfy_quant" in t for t in tail):
                hint = ("\n\n→ Model chính này lưu kiểu nén int8 theo cách cũ (ghi trong metadata của file), Tela không đọc được. "
                        "Chọn model khác ở ô checkpoint, ví dụ Minimax-h3_Singularity_ref2va_v3_pruned_int8, Singularity v1.3 "
                        "hoặc minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.")
            raise RuntimeError("tela render lỗi (mã %s):\n%s%s" % (proc.returncode, "\n".join(tail[-15:]), hint))
        wall = time.time() - t0
        images, audio_out = _read_video(out)
        if mode == "face_refine" and images.shape[1:3] == cu8.shape[1:3]:
            images = _keep_inside_mask(images, cu8, mu8[..., 0])
        info = f"{mode} · {size_s} · {images.shape[0]} frames · {wall:.0f} s\n{summary}"
        print("[NPC Tela CLI] " + info)
        return (images, audio_out, out, info)
