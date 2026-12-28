"""Chia video dẫn dài thành nhiều đoạn gối nhau, rồi nối kết quả lại.

Motion swap một lượt 14-15 giây có khi lệch động tác ở giữa clip (2 trong 3 lượt thử 19/12); các đoạn
ngắn đã thử đều khớp. Mỗi đoạn vẫn phải đúng mốc 17k+5 frame của H3.

Cách nối:
1. Khớp cỡ/vị trí nền của đoạn sau vào đoạn trước (hai lượt render thường lệch vài %).
2. Trong khúc gối nhau, chọn khung nối sao cho mỗi bên dùng phần có chuyển động giống video dẫn nhất
   và tránh khung bị khựng; ưu tiên lúc người ít động.
3. Quanh chỗ nối, nắn dần tư thế đoạn trước sang đoạn sau bằng optical flow (cắt thẳng thì thấy khựng 1 khung).
4. Sau chỗ nối, thả dần phần chỉnh cỡ và màu về 0 để không thấy nền giật.
"""
import math

import numpy as np

FPS = 24
OVERLAP = 34          # khoảng 1,4 giây
EASE = 60             # 2,5 giây
MORPH = 6             # nắn dần tư thế trong 6 khung trước và 6 khung sau chỗ nối
MARGIN = MORPH + 1    # không nối sát mép khúc gối, trừ khi hai đoạn gần trùng nhau (vd ở khung ghim ảnh neo)
SAME = 1.0            # % bóng mờ dưới mức này coi như trùng nhau
GHOST = 1.0           # phạt bóng mờ, tính theo mức trung vị của khúc gối


def up_frames(n):
    """Mốc 17k+5 nhỏ nhất mà không nhỏ hơn n."""
    return 17 * max(1, math.ceil((n - 5) / 17.0)) + 5


def plan_segments(total, max_seconds, fps=FPS, overlap=OVERLAP):
    """[(bắt đầu, số frame)]. Một phần tử = không cần chia."""
    limit = up_frames(math.ceil(max_seconds * fps - 1e-6)) if max_seconds > 0 else 0
    if max_seconds <= 0 or total <= max(limit, 73):
        return [(0, total)]
    limit = max(limit, 73)
    n = 2
    while True:
        length = up_frames(math.ceil((total + (n - 1) * overlap) / n))
        if length <= limit:
            break
        n += 1
    return [(int(round(i * (total - length) / (n - 1))), length) for i in range(n)]


def slice_audio(audio, start, frames, fps=FPS):
    if audio is None:
        return None
    sr = int(audio["sample_rate"])
    a = int(round(start / fps * sr))
    b = int(round((start + frames) / fps * sr))
    return {"waveform": audio["waveform"][..., a:b], "sample_rate": sr}


def _small(f, w=160):
    import cv2
    h = max(2, int(round(f.shape[0] * w / f.shape[1])))
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)


def _estimate(src, dst, sift, matcher):
    """(tỉ lệ, dx, dy) ở tâm khung, đưa src khớp vào dst; None nếu không đủ điểm tin cậy."""
    import cv2
    h, w = src.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[:, : int(w * 0.25)] = 255
    mask[:, int(w * 0.75):] = 255
    mask[: int(h * 0.18)] = 255
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), mask)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(dst, cv2.COLOR_RGB2GRAY), mask)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    good = [p[0] for p in matcher.knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 20:
        return None
    M, inl = cv2.estimateAffinePartial2D(np.float32([k1[g.queryIdx].pt for g in good]),
                                         np.float32([k2[g.trainIdx].pt for g in good]), ransacReprojThreshold=3)
    if M is None or int(inl.sum()) < 15 or inl.mean() < 0.3:
        return None
    s = float(np.hypot(M[0, 0], M[1, 0]))
    c = M @ np.array([w / 2, h / 2, 1.0]) - [w / 2, h / 2]
    if not 0.88 <= s <= 1.14 or abs(c[0]) > 0.08 * w or abs(c[1]) > 0.08 * h:
        return None
    return s, float(c[0]), float(c[1])


def _warp(f, s, dx, dy):
    import cv2
    h, w = f.shape[:2]
    return cv2.warpAffine(f, np.float32([[s, 0, w / 2 - w / 2 * s + dx], [0, s, h / 2 - h / 2 * s + dy]]), (w, h),
                          flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def _motion_error(frames, guide):
    """Sai khác chuyển động (optical flow) so với video dẫn, từng khung."""
    import cv2
    g = [cv2.cvtColor(_small(f), cv2.COLOR_RGB2GRAY) for f in guide]
    v = [cv2.cvtColor(_small(f), cv2.COLOR_RGB2GRAY) for f in frames]
    out = [0.0]
    for i in range(1, len(v)):
        fg = cv2.calcOpticalFlowFarneback(g[i - 1], g[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fv = cv2.calcOpticalFlowFarneback(v[i - 1], v[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        out.append(float(np.linalg.norm(fg - fv, axis=2).mean()))
    return np.array(out)


def _shape_error(frames, guide):
    """Sai khác hướng đường nét so với video dẫn, từng khung (0-1). Bắt được tay chân thừa mà optical flow bỏ sót."""
    import cv2

    def grad(f):
        x = cv2.GaussianBlur(cv2.cvtColor(_small(f, 184), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
        gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)
        n = np.sqrt(gx * gx + gy * gy) + 8
        return gx / n, gy / n

    out = []
    for f, h in zip(frames, guide):
        (a, b), (c, d) = grad(f), grad(h)
        out.append(float((1 - np.abs(a * c + b * d)).mean()))
    return np.array(out)


def _flow(src, dst):
    """Optical flow src -> dst ở nửa cỡ, trả về đúng cỡ khung."""
    import cv2
    h, w = src.shape[:2]
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA) for f in (src, dst)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # làm mượt mạnh: sigma nhỏ làm huy hiệu, gấu áo bị xoắn
    fl = cv2.GaussianBlur(dis.calc(g[0], g[1], None), (0, 0), 25)
    return cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32([w / (w // 2), h / (h // 2)])


def _morph(fa, fb, t, mix):
    """Khung trung gian: tư thế ở mức t (0 = fa, 1 = fb), màu trộn theo mix."""
    import cv2
    h, w = fa.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def pull(f, fl, k):
        return cv2.remap(f, gx + k * fl[..., 0], gy + k * fl[..., 1], cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    out = 0.0
    if mix < 1:
        out = out + (1 - mix) * pull(fa, _flow(fb, fa), t)
    if mix > 0:
        out = out + mix * pull(fb, _flow(fa, fb), 1 - t)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _ghost(fa, fb):
    """% điểm ảnh vẫn lệch mạnh sau khi nắn tư thế: trộn hai khung này thì chỗ đó thành bóng mờ (gấu áo, tay áo rộng)."""
    import cv2
    x, y = _morph(fa, fb, 0.5, 0).astype(np.int16), _morph(fa, fb, 0.5, 1).astype(np.int16)
    d = cv2.GaussianBlur(np.abs(x - y).max(2).astype(np.float32), (0, 0), 2)
    return 100.0 * float((d > 45).mean())


def _jerk(frames):
    """Độ khựng từng khung: sai khác giữa khung thật và khung đoán từ hai khung kề."""
    g = [_small(f, 368) for f in frames]
    out = [0.0]
    for i in range(1, len(g) - 1):
        out.append(float(np.abs(_morph(g[i - 1], g[i + 1], 0.5, 0.5).astype(np.float32) - g[i]).mean()))
    return np.array(out + [0.0])


def join(prev, nxt, start, guide):
    """Nối nxt (uint8, bắt đầu ở khung `start` của video dẫn) vào prev. Trả (frames, khung nối, ghi chú)."""
    import cv2
    ov = prev.shape[0] - start
    if ov <= 2 * MARGIN + 2:
        return np.concatenate([prev[:start + ov // 2], nxt[ov // 2:]]), start + ov // 2, "gối ngắn, cắt thẳng"
    a = prev[start:]
    b = nxt[:ov]

    sift, matcher = cv2.SIFT_create(4000), cv2.BFMatcher()
    pts = []
    for i in range(0, ov, 3):
        e = _estimate(b[i], a[i], sift, matcher)
        if e is not None:
            pts.append((i, *e))
    if len(pts) >= 4:
        P = np.array(pts)
        fit = [np.polyfit(P[:, 0], P[:, k], 1) for k in (1, 2, 3)]

        def tr(i):
            return tuple(float(np.polyval(c, min(max(i, P[0, 0]), P[-1, 0]))) for c in fit)
    else:
        def tr(i):
            return 1.0, 0.0, 0.0

    bw = np.stack([_warp(b[i], *tr(i)) for i in range(ov)])
    sa = np.stack([_small(f) for f in a]).astype(np.float32)
    sb = np.stack([_small(f) for f in bw]).astype(np.float32)
    ea, eb = _motion_error(a, guide[start:start + ov]), _motion_error(bw, guide[start:start + ov])
    ha, hb = _shape_error(a, guide[start:start + ov]), _shape_error(bw, guide[start:start + ov])
    ja, jb = _jerk(a), _jerk(bw)
    same = np.array([float(np.abs(sa[i] - sb[i]).mean()) for i in range(ov)])
    gh = np.array([_ghost(_small(a[i], 368), _small(bw[i], 368)) for i in range(ov)])
    norm = max(1e-6, float((ea[1:].mean() + eb[1:].mean()) / 2))
    best = None
    for s in range(2, ov - 1):
        if not MARGIN <= s < ov - MARGIN and gh[s] > SAME:
            continue
        # nối lúc hai đoạn giống nhau và đang ít động; đoạn nào có khung khựng thì dùng đoạn kia ở khung đó
        w = slice(max(0, s - MORPH), s + MORPH)
        blend = float(same[w].mean() + ja[w].mean() + jb[w].mean()) / 10.0
        jerk = float(ja[:s].sum() + jb[s:].sum()) / 10.0
        drift = (ea[1:s].sum() + eb[s + 1:].sum()) / norm / ov
        shape = ha[:s].sum() + hb[s:].sum()
        cost = blend + jerk + 1.5 * drift + shape + GHOST * float(gh[s - 1:s + 1].mean()) / max(0.5, float(np.median(gh)))
        if best is None or cost < best[0]:
            best = (cost, s)
    _, s = best

    near = range(max(0, s - 6), min(ov, s + 3))
    colour = np.median([np.median((sa[i] - sb[i]).reshape(-1, 3), axis=0) for i in near], axis=0)
    colour = np.clip(colour, -10, 10)
    sc, dx, dy = tr(s)
    head, tail = prev[:start + s].copy(), nxt[s:].copy()
    if sc >= 1.0:          # đoạn sau rộng hơn: phóng nó lên rồi thả dần
        post, pre = (sc, dx, dy), None
    else:                  # đoạn sau hẹp hơn: phóng dần đoạn trước cho tới chỗ nối
        post, pre = None, (1.0 / sc, -dx / sc, -dy / sc)

    def ease(t):
        return 1.0 - t * t * (3.0 - 2.0 * t)

    for k in range(min(EASE, tail.shape[0])):
        e = ease(k / float(EASE))
        f = tail[k]
        if post:
            f = _warp(f, 1 + (post[0] - 1) * e, post[1] * e, post[2] * e)
        tail[k] = np.clip(f.astype(np.float32) + colour * e, 0, 255).round().astype(np.uint8)
    if pre:
        n = head.shape[0]
        for k in range(min(EASE, n)):
            e = ease(k / float(EASE))
            head[n - 1 - k] = _warp(head[n - 1 - k], 1 + (pre[0] - 1) * e, pre[1] * e, pre[2] * e)
    # nắn tư thế: cả hai bên đã cùng cỡ nền và màu ở sát chỗ nối
    joined = np.concatenate([head, tail])
    m1, m2 = min(MORPH, s), min(MORPH, ov - s)   # sát mép khúc gối thì nắn ngắn lại
    for i in range(s - m1, s + m2):
        x = (i - (s - m1) + 0.5) / (2.0 * m1) if i < s else 0.5 + (i - s + 0.5) / (2.0 * m2)
        t = x * x * (3 - 2 * x)
        mix = float(np.clip((i - s + 0.5) / 2.0 + 0.5, 0, 1))
        fa, fb = a[i], b[i]
        if post:
            e = ease(max(0, i - s) / float(EASE))
            z = (1 + (post[0] - 1) * e, post[1] * e, post[2] * e)
            fb = _warp(fb, *z)
            if e < 1:          # đưa đoạn trước về cùng cỡ đang thả dần
                q = z[0] / post[0]
                fa = _warp(fa, q, z[1] - q * post[1], z[2] - q * post[2])
        else:
            e = ease(max(0, s - 1 - i) / float(EASE))
            z = (1 + (pre[0] - 1) * e, pre[1] * e, pre[2] * e)
            fa = _warp(fa, *z)
            if e < 1:
                q = z[0] / pre[0]
                fb = _warp(fb, q, z[1] - q * pre[1], z[2] - q * pre[2])
        fb = np.clip(fb.astype(np.float32) + colour * ease(max(0, i - s) / float(EASE)), 0, 255).round().astype(np.uint8)
        joined[start + i] = _morph(fa, fb, t, mix)
    note = f"nối ở giây {(start + s) / FPS:.2f}, lệch cỡ {100 * (sc - 1):+.1f}%, bóng mờ {gh[s]:.1f}%"
    return joined, start + s, note


def join_audio(parts, seams, starts, total, fps=FPS):
    """Nối tiếng của các đoạn tại khung nối, chuyển mềm 20 ms (dùng khi Tela tự sinh tiếng)."""
    import torch
    sr = int(parts[0]["sample_rate"])
    out = parts[0]["waveform"]
    fade = int(sr * 0.02)
    for part, seam, start in zip(parts[1:], seams, starts[1:]):
        cut, off = int(seam / fps * sr), int((seam - start) / fps * sr)
        w = part["waveform"][..., off:]
        head = out[..., :cut + fade]
        n = min(fade, w.shape[-1], max(0, head.shape[-1] - cut))
        if n > 0:
            r = torch.linspace(0, 1, n)
            mix = head[..., cut:cut + n] * (1 - r) + w[..., :n] * r
            out = torch.cat([head[..., :cut], mix, w[..., n:]], dim=-1)
        else:
            out = torch.cat([head[..., :cut], w], dim=-1)
    return {"waveform": out[..., : int(total / fps * sr)], "sample_rate": sr}
