"""NPC Tela Bridge: send per-frame IMAGE / MASK batches to the official Tela ComfyUI nodes.

The official tela/comfyui pack takes reference videos and the inpaint canvas as file paths and the
mask as a single PNG. These two nodes encode ComfyUI frame batches to H.264 mp4 (via imageio-ffmpeg)
and return the same TELA_REFS / TELA_INPAINT bundles the official TelaVideoRender node consumes.
"""
import base64
import os
import subprocess
import time

import numpy as np


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _temp_dir():
    try:
        import folder_paths
        d = os.path.join(folder_paths.get_temp_directory(), "npc_tela")
    except Exception:
        d = os.path.join(os.getcwd(), "temp", "npc_tela")
    os.makedirs(d, exist_ok=True)
    return d


def _frames_to_mp4(frames_u8, fps, crf, tag):
    """frames_u8: uint8 array [N, H, W, 3]. Returns the mp4 path."""
    n, h, w, _ = frames_u8.shape
    path = os.path.join(_temp_dir(), f"{tag}_{int(time.time() * 1000)}.mp4")
    cmd = [_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-preset", "fast", path]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames_u8).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.decode(errors="replace")[:500])
    return path


def _images_u8(images):
    arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
    if arr.ndim == 3:
        arr = arr[None]
    arr = arr[..., :3]
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _mask_u8(mask):
    arr = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
    if arr.ndim == 2:
        arr = arr[None]
    g = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=-1)


def _data_uri(path):
    with open(path, "rb") as f:
        return "data:video/mp4;base64," + base64.b64encode(f.read()).decode("ascii")


class NPCTelaVideoRef:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Frames of the reference video (24 fps)"}),
                "size": ("STRING", {"default": "", "tooltip": "Optional Tela size for this video ref, e.g. 0.6mp. Empty = Tela default"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            },
            "optional": {
                "prev_refs": ("TELA_REFS",),
            },
        }

    RETURN_TYPES = ("TELA_REFS",)
    RETURN_NAMES = ("refs",)
    FUNCTION = "build"
    CATEGORY = "tela/npc bridge"

    def build(self, images, size, fps, prev_refs=None):
        out = {
            "refs": list(prev_refs.get("refs", [])) if prev_refs else [],
            "videos": list(prev_refs.get("videos", [])) if prev_refs else [],
            "audios": list(prev_refs.get("audios", [])) if prev_refs else [],
            "refmod": list(prev_refs.get("refmod", [])) if prev_refs else [],
        }
        path = _frames_to_mp4(_images_u8(images), fps, 10, "ref")
        item = {"data": _data_uri(path)}
        if size.strip():
            item["size"] = size.strip()
        out["videos"].append(item)
        return (out,)


class NPCTelaVideoInpaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "canvas": ("IMAGE", {"tooltip": "Video frames to edit (the canvas)"}),
                "mask": ("MASK", {"tooltip": "Per-frame mask, white = repaint"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.05}),
                "diff_diffusion": (["auto", "on", "off"], {"default": "auto"}),
                "mask_grow": ("INT", {"default": 36, "min": 0, "max": 256}),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 256}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            },
        }

    RETURN_TYPES = ("TELA_INPAINT",)
    RETURN_NAMES = ("inpaint",)
    FUNCTION = "build"
    CATEGORY = "tela/npc bridge"

    def build(self, canvas, mask, denoise, diff_diffusion, mask_grow, mask_feather, fps):
        cv = _images_u8(canvas)
        mk = _mask_u8(mask)
        if mk.shape[1:3] != cv.shape[1:3]:
            raise ValueError(f"mask size {mk.shape[1:3]} != canvas size {cv.shape[1:3]}")
        out = {
            "denoise": float(denoise),
            "diff-diffusion": diff_diffusion,
            "canvas": _data_uri(_frames_to_mp4(cv, fps, 10, "canvas")),
            "inpaint_mask": _data_uri(_frames_to_mp4(mk, fps, 10, "mask")),
        }
        if mask_grow > 0:
            out["mask_grow"] = int(mask_grow)
        if mask_feather > 0:
            out["mask_feather"] = int(mask_feather)
        return (out,)


class NPCTelaSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("size", "frames")
    FUNCTION = "measure"
    CATEGORY = "tela/npc bridge"

    def measure(self, images):
        n, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        return (f"{w}x{h}", n)


from .tela_cli import NPCTelaRenderCLI  # noqa: E402
from .guide_loader import NPCLoadGuideVideo  # noqa: E402
from .join_clips import NPCJoinClips  # noqa: E402

NODE_CLASS_MAPPINGS = {
    "NPCTelaVideoRef": NPCTelaVideoRef,
    "NPCTelaVideoInpaint": NPCTelaVideoInpaint,
    "NPCTelaSize": NPCTelaSize,
    "NPCTelaRenderCLI": NPCTelaRenderCLI,
    "NPCLoadGuideVideo": NPCLoadGuideVideo,
    "NPCJoinClips": NPCJoinClips,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NPCJoinClips": "NPC Ghép các đoạn (kèm nhạc gốc)",
    "NPCLoadGuideVideo": "NPC Nạp video động tác (theo giây)",
    "NPCTelaRenderCLI": "NPC Tela Render (CLI, đổi model/LoRA từng lượt)",
    "NPCTelaSize": "NPC Tela Size (WxH + frames)",
    "NPCTelaVideoRef": "NPC Tela Video Ref (frames → mp4)",
    "NPCTelaVideoInpaint": "NPC Tela Video Inpaint (frames + mask → mp4)",
}
