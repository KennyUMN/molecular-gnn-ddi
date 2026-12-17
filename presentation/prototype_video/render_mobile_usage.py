#!/usr/bin/env python3
"""Render 720x1280 (9:16 portrait) @ 30fps mobile app usage demo video from real PharmaGNN screenshots."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent
SHOTS_DIR = BASE_DIR / "shots_mobile"
FRAMES_DIR = BASE_DIR / "frames_mobile"
META_PATH = SHOTS_DIR / "metadata.json"

W, H = 720, 1280
FPS = 30

# Phone screen placement inside the 720x1280 portrait frame.
# Reserves top (0..82) for compact step pill and bottom (1202..1274) for caption/disclaimer
# so overlays never obscure the genuine mobile UI.
SCREEN_X = 24
SCREEN_Y = 84
SCREEN_W = 672
SCREEN_H = 1112
SCREEN_R = 24

VP_W = 390.0
VP_H = 645.0
SCALE_X = SCREEN_W / VP_W
SCALE_Y = SCREEN_H / VP_H

FONT_PATH = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_REG = 0
FONT_BOLD = 1
FONT_MED = 10

# Clinical daylight/slate palette aligned with PharmaGNN
TEAL_DARK = (10, 31, 43)
TEAL_MID = (14, 90, 109)
TEAL_BRIGHT = (57, 184, 203)
SLATE_DARK = (15, 23, 42)
SLATE_CARD = (20, 31, 46)
SLATE_BORDER = (51, 65, 85)
SLATE_MUTED = (148, 163, 184)
WHITE = (255, 255, 255)
AMBER = (217, 119, 6)
AMBER_BORDER = (245, 158, 11)
AMBER_LIGHT = (254, 243, 199)
RED_HIGH = (200, 44, 32)
RED_BRIGHT = (239, 68, 68)
GREEN_SAFE = (22, 128, 90)


def load_font(size: int, weight: int = FONT_REG) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size, index=weight)


F_HERO = load_font(44, FONT_BOLD)
F_SUB = load_font(20, FONT_REG)
F_EYEBROW = load_font(15, FONT_BOLD)
F_STEP = load_font(21, FONT_BOLD)
F_BOTTOM = load_font(18, FONT_BOLD)
F_BOTTOM_SM = load_font(17, FONT_BOLD)
F_CHIP = load_font(16, FONT_BOLD)
F_LAY_BADGE = load_font(19, FONT_BOLD)
F_LAY_SUB = load_font(16, FONT_BOLD)
F_LAY_REASON = load_font(22, FONT_MED)
F_END_TITLE = load_font(38, FONT_BOLD)
F_END_NOTE = load_font(21, FONT_MED)
F_END_FOOT = load_font(16, FONT_REG)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_gradient_bg() -> Image.Image:
    bg = Image.new("RGB", (W, H), TEAL_DARK)
    draw = ImageDraw.Draw(bg)
    for y in range(H):
        ratio = y / (H - 1)
        r = int(9 + ratio * 7)
        g = int(26 + ratio * 22)
        b = int(38 + ratio * 25)
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    draw.rectangle([0, 0, W, 5], fill=TEAL_BRIGHT)
    return bg


def make_rounded_mask(w: int, h: int, r: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    return mask


GRADIENT_BG = make_gradient_bg()
SCREEN_MASK = make_rounded_mask(SCREEN_W, SCREEN_H, SCREEN_R)


def map_box(box: dict[str, float]) -> tuple[float, float, float, float]:
    x0 = SCREEN_X + box["x"] * SCALE_X
    y0 = SCREEN_Y + box["y"] * SCALE_Y
    x1 = x0 + box["width"] * SCALE_X
    y1 = y0 + box["height"] * SCALE_Y
    return (x0, y0, x1, y1)


def box_center(box: dict[str, float]) -> tuple[float, float]:
    x0, y0, x1, y1 = map_box(box)
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def union_rects(r1: tuple[float, float, float, float], r2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (min(r1[0], r2[0]), min(r1[1], r2[1]), max(r1[2], r2[2]), max(r1[3], r2[3]))


def clamp_rect_to_screen(r: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (
        max(SCREEN_X + 6, r[0]),
        max(SCREEN_Y + 6, r[1]),
        min(SCREEN_X + SCREEN_W - 6, r[2]),
        min(SCREEN_Y + SCREEN_H - 6, r[3]),
    )


def place_phone_screen(canvas: Image.Image, shot: Image.Image) -> None:
    """Composite a real mobile screenshot cleanly inside a subtle phone frame."""
    d = ImageDraw.Draw(canvas)
    # Soft outer phone bezel
    d.rounded_rectangle(
        [SCREEN_X - 5, SCREEN_Y - 5, SCREEN_X + SCREEN_W + 5, SCREEN_Y + SCREEN_H + 5],
        radius=SCREEN_R + 4,
        fill=(15, 23, 42, 255),
        outline=(71, 85, 105, 255),
        width=2,
    )
    canvas.paste(shot, (SCREEN_X, SCREEN_Y), SCREEN_MASK)
    # Subtle glass rim highlight
    d.rounded_rectangle(
        [SCREEN_X, SCREEN_Y, SCREEN_X + SCREEN_W, SCREEN_Y + SCREEN_H],
        radius=SCREEN_R,
        outline=(148, 163, 184, 120),
        width=2,
    )


def draw_top_step_pill(overlay: Image.Image, text: str, accent: tuple[int, int, int]) -> None:
    """Compact step pill in top header bar (outside the phone UI)."""
    d = ImageDraw.Draw(overlay)
    tb = d.textbbox((0, 0), text, font=F_STEP)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pill_w = min(W - 32, tw + 56)
    pill_h = 46
    x0 = (W - pill_w) // 2
    y0 = 20
    x1 = x0 + pill_w
    y1 = y0 + pill_h

    d.rounded_rectangle([x0, y0, x1, y1], radius=23, fill=(15, 23, 42, 250), outline=(*accent, 255), width=2)
    d.ellipse([x0 + 18, y0 + 16, x0 + 32, y0 + 30], fill=(*accent, 255))
    d.text((x0 + 42, y0 + (pill_h - th) // 2 - 2), text, font=F_STEP, fill=(255, 255, 255, 255))


def draw_bottom_caption(
    overlay: Image.Image,
    text: str,
    accent: tuple[int, int, int] = TEAL_BRIGHT,
    bg: tuple[int, int, int] = SLATE_DARK,
    text_color: tuple[int, int, int] = WHITE,
    font: ImageFont.FreeTypeFont = F_BOTTOM,
) -> None:
    """Compact high-contrast caption/disclaimer pill below the phone frame."""
    d = ImageDraw.Draw(overlay)
    tb = d.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    bw = min(W - 24, tw + 42)
    bh = 48
    x0 = (W - bw) // 2
    y0 = 1212
    x1 = x0 + bw
    y1 = y0 + bh

    d.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(*bg, 252), outline=(*accent, 255), width=2)
    d.rounded_rectangle([x0 + 10, y0 + 10, x0 + 15, y1 - 10], radius=2, fill=(*accent, 255))
    tx = x0 + 24 + max(0, (bw - 34 - tw) // 2)
    ty = y0 + (bh - th) // 2 - 2
    d.text((tx, ty), text, font=font, fill=(*text_color, 255))


def draw_highlight_box(
    overlay: Image.Image,
    rect: tuple[float, float, float, float],
    color: tuple[int, int, int],
    t_sec: float,
    pad: int = 6,
    radius: int = 12,
) -> None:
    r = clamp_rect_to_screen((rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad))
    x0, y0, x1, y1 = r
    pulse = 0.5 + 0.5 * math.sin(t_sec * 6.0)
    halo_a = int(60 + 70 * pulse)
    fill_a = int(12 + 12 * pulse)

    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], radius=radius + 3, outline=(*color, halo_a), width=4)
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=(*color, fill_a), outline=(*color, 250), width=4)


def draw_touch_tap(overlay: Image.Image, x: float, y: float, tap_progress: float | None = None) -> None:
    """Mobile touch indicator (clean translucent fingertip dot + expanding tap ripple)."""
    d = ImageDraw.Draw(overlay)
    ix, iy = int(round(x)), int(round(y))

    if tap_progress is not None and 0.0 <= tap_progress <= 1.0:
        r = int(16 + 38 * ease_out(tap_progress))
        a = int(235 * (1.0 - tap_progress))
        d.ellipse([ix - r, iy - r, ix + r, iy + r], outline=(239, 68, 68, a), width=4)
        r2 = int(10 + 18 * ease_out(tap_progress))
        d.ellipse([ix - r2, iy - r2, ix + r2, iy + r2], fill=(239, 68, 68, int(a * 0.38)))

    # Fingertip touch ring
    d.ellipse([ix - 17, iy - 17, ix + 17, iy + 17], fill=(15, 23, 42, 165), outline=(255, 255, 255, 250), width=3)
    d.ellipse([ix - 7, iy - 7, ix + 7, iy + 7], fill=(57, 184, 203, 255))


def draw_layperson_mobile_card(overlay: Image.Image) -> None:
    """Opaque high-contrast layperson summary card docked neatly over the lower portion of the phone screen,
    keeping Warfarin + Aspirin, High Risk, Multimodal badge, 27.0% score, and gauge 100% unobstructed."""
    d = ImageDraw.Draw(overlay)
    x0 = SCREEN_X + 18
    x1 = SCREEN_X + SCREEN_W - 18
    y0 = 842
    y1 = SCREEN_Y + SCREEN_H - 18

    # Shadow & fully opaque card container (zero bleed-through)
    d.rounded_rectangle([x0 + 2, y0 + 4, x1 + 2, y1 + 4], radius=18, fill=(15, 23, 42, 130))
    d.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=(15, 23, 42, 255), outline=(239, 68, 68, 255), width=3)

    # Eyebrow label
    d.text((x0 + 20, y0 + 16), "HASIL AKHIR UNTUK ORANG AWAM", font=F_EYEBROW, fill=(148, 163, 184, 255))

    # Traffic-light pills: Aman | Hati-hati / BAHAYA
    chips = [
        ("Aman", False, GREEN_SAFE),
        ("Hati-hati / BAHAYA", True, RED_HIGH),
    ]
    cx = x0 + 20
    cy = y0 + 42
    for label, active, col in chips:
        tb = d.textbbox((0, 0), label, font=F_LAY_BADGE)
        tw = tb[2] - tb[0]
        cw = tw + 34
        ch = 40
        if active:
            d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=20, fill=(*col, 255), outline=(254, 202, 202, 255), width=2)
            d.text((cx + 17, cy + 8), label, font=F_LAY_BADGE, fill=(255, 255, 255, 255))
        else:
            d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=20, fill=(30, 41, 59, 255), outline=(71, 85, 105, 255), width=1)
            d.text((cx + 17, cy + 8), label, font=F_LAY_BADGE, fill=(148, 163, 184, 255))
        cx += cw + 12

    # Divider
    d.line([(x0 + 20, y0 + 96), (x1 - 20, y0 + 96)], fill=(51, 65, 85, 255), width=1)

    # 1-sentence plain Indonesian explanation
    reason = (
        "Kombinasi Warfarin dan Aspirin pada pasien lansia "
        "(usia 78, eGFR 24) berisiko tinggi memicu perdarahan serius; "
        "hindari pemakaian bersama tanpa dokter."
    )
    lines = wrap_text(d, reason, F_LAY_REASON, (x1 - x0) - 44)
    ry = y0 + 112
    for line in lines:
        d.text((x0 + 22, ry), line, font=F_LAY_REASON, fill=(248, 250, 252, 255))
        ry += 32

    # Mini footer tag inside card
    tag = "Skor klinis Multimodal ADE: 27,0% (High Risk · MIMIC-IV)"
    d.text((x0 + 22, y1 - 36), tag, font=F_LAY_SUB, fill=(254, 243, 199, 255))


def draw_progress_bar(img: Image.Image, frac: float) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, H - 6, W, H], fill=(15, 23, 42))
    pw = int(round(W * max(0.0, min(1.0, frac))))
    if pw > 0:
        d.rectangle([0, H - 6, pw, H], fill=TEAL_BRIGHT)
    return out


def render_intro_frame(shot_initial: Image.Image, p: float) -> Image.Image:
    """0-2s: Required title 'Prototipe PharmaGNN di HP - Cara Pakai' + genuine mobile UI preview below."""
    canvas = GRADIENT_BG.copy().convert("RGBA")
    d = ImageDraw.Draw(canvas)

    # Eyebrow pill
    eyebrow = "DEMO APLIKASI MOBILE ASLI  •  9:16"
    eb = d.textbbox((0, 0), eyebrow, font=F_EYEBROW)
    ew = eb[2] - eb[0]
    px = (W - ew) // 2 - 20
    d.rounded_rectangle([px, 56, px + ew + 40, 88], radius=16, fill=(14, 90, 109, 210), outline=(57, 184, 203, 230), width=1)
    d.text(((W - ew) // 2, 63), eyebrow, font=F_EYEBROW, fill=(224, 247, 250, 255))

    # Required exact title wrapped cleanly across 2 balanced lines
    lines = ["Prototipe PharmaGNN", "di HP - Cara Pakai"]
    ty = 114
    for line in lines:
        tb = d.textbbox((0, 0), line, font=F_HERO)
        tw = tb[2] - tb[0]
        d.text(((W - tw) // 2, ty), line, font=F_HERO, fill=(255, 255, 255, 255))
        ty += 56

    # Accent divider
    d.rounded_rectangle([(W - 120) // 2, 238, (W + 120) // 2, 244], radius=3, fill=(57, 184, 203, 255))

    # 3 step chips
    chips = ["1. Pilih Obat", "2. Prediksi GNN", "3. Profil Pasien"]
    cws = [d.textbbox((0, 0), c, font=F_CHIP)[2] + 28 for c in chips]
    gap = 12
    total_w = sum(cws) + gap * (len(chips) - 1)
    cx = (W - total_w) // 2
    cy = 266
    for c, cw in zip(chips, cws):
        d.rounded_rectangle([cx, cy, cx + cw, cy + 38], radius=19, fill=(15, 23, 42, 225), outline=(71, 85, 105, 230), width=1)
        cb = d.textbbox((0, 0), c, font=F_CHIP)
        d.text((cx + (cw - (cb[2] - cb[0])) // 2, cy + 9), c, font=F_CHIP, fill=(226, 232, 240, 255))
        cx += cw + gap

    # Live mobile UI preview rising smoothly in the lower 72% of the portrait screen
    preview_w = 576
    preview_h = int(round(preview_w * (SCREEN_H / SCREEN_W)))
    preview_img = shot_initial.resize((preview_w, preview_h), Image.Resampling.LANCZOS)
    pmask = make_rounded_mask(preview_w, preview_h, 24)
    slide_off = int(round((1.0 - ease_out(min(1.0, p / 0.45))) * 34))
    px0 = (W - preview_w) // 2
    py0 = 342 + slide_off

    # Phone bezel around live mobile UI preview
    d.rounded_rectangle(
        [px0 - 6, py0 - 6, px0 + preview_w + 6, py0 + preview_h + 6],
        radius=28,
        fill=(15, 23, 42, 255),
        outline=(57, 184, 203, 200),
        width=2,
    )
    canvas.paste(preview_img, (px0, py0), pmask)

    return canvas.convert("RGB")


def render_endcard_frame(shot_multimodal: Image.Image, p: float) -> Image.Image:
    """17-19.5s: Endcard with real mobile UI backdrop + mandatory disclaimer + ONNX CPU note."""
    canvas = GRADIENT_BG.copy().convert("RGBA")

    # Place subtly blurred real mobile UI inside phone frame behind dark frosted scrim
    bg_phone = shot_multimodal.filter(ImageFilter.GaussianBlur(radius=3))
    place_phone_screen(canvas, bg_phone)

    # Dark clinical scrim over phone for WCAG AAA legibility while keeping real app context visible
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ds = ImageDraw.Draw(scrim)
    ds.rounded_rectangle(
        [SCREEN_X, SCREEN_Y, SCREEN_X + SCREEN_W, SCREEN_Y + SCREEN_H],
        radius=SCREEN_R,
        fill=(10, 22, 34, 212),
    )
    canvas = Image.alpha_composite(canvas, scrim)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Top badge
    eyebrow = "DISCLAIMER EDUKASI  •  PHARMAGNN"
    eb = d.textbbox((0, 0), eyebrow, font=F_EYEBROW)
    ew = eb[2] - eb[0]
    px = (W - ew) // 2 - 20
    d.rounded_rectangle([px, 316, px + ew + 40, 350], radius=17, fill=(120, 53, 15, 255), outline=(251, 191, 36, 255), width=2)
    d.text(((W - ew) // 2, 324), eyebrow, font=F_EYEBROW, fill=(254, 243, 199, 255))

    # Main disclaimer card (fully opaque)
    cx0, cy0, cx1, cy1 = 54, 384, W - 54, 628
    d.rounded_rectangle([cx0, cy0, cx1, cy1], radius=20, fill=(15, 23, 42, 255), outline=(251, 191, 36, 255), width=3)

    main_txt = "Prototipe edukasi - bukan pengganti dokter"
    lines = wrap_text(d, main_txt, F_END_TITLE, (cx1 - cx0) - 64)
    line_h = 54
    start_y = cy0 + ((cy1 - cy0) - len(lines) * line_h) // 2
    for i, line in enumerate(lines):
        lb = d.textbbox((0, 0), line, font=F_END_TITLE)
        lw = lb[2] - lb[0]
        d.text(((W - lw) // 2, start_y + i * line_h), line, font=F_END_TITLE, fill=(255, 255, 255, 255))

    # ONNX CPU footnote card (fully opaque)
    nx0, ny0, nx1, ny1 = 68, 670, W - 68, 822
    d.rounded_rectangle([nx0, ny0, nx1, ny1], radius=16, fill=(14, 49, 64, 255), outline=(57, 184, 203, 255), width=2)
    note_txt = "ONNX CPU: inferensi median ~0,22 ms/pasangan (tanpa featurization)"
    nlines = wrap_text(d, note_txt, F_END_NOTE, (nx1 - nx0) - 48)
    n_lh = 34
    n_sy = ny0 + ((ny1 - ny0) - len(nlines) * n_lh) // 2
    for i, line in enumerate(nlines):
        lb = d.textbbox((0, 0), line, font=F_END_NOTE)
        lw = lb[2] - lb[0]
        d.text(((W - lw) // 2, n_sy + i * n_lh), line, font=F_END_NOTE, fill=(224, 247, 250, 255))

    # Subtle bottom footer
    foot = "PharmaGNN · Molecular DDI & Clinical ADE Prototype"
    fb = d.textbbox((0, 0), foot, font=F_END_FOOT)
    fw = fb[2] - fb[0]
    d.text(((W - fw) // 2, 876), foot, font=F_END_FOOT, fill=(186, 201, 218, 255))

    if p < 0.15:
        alpha = ease_out(p / 0.15)
        a_band = overlay.split()[3].point(lambda v: int(v * alpha))
        overlay.putalpha(a_band)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def main() -> None:
    meta: dict[str, Any] = json.loads(META_PATH.read_text(encoding="utf-8"))

    # Load and resize all genuine mobile screenshots cleanly to SCREEN_W x SCREEN_H
    shots: dict[str, Image.Image] = {}
    boxes: dict[str, dict[str, Any]] = {}
    for name, info in meta["shots"].items():
        im = Image.open(info["file"]).convert("RGB")
        if im.size != (SCREEN_W, SCREEN_H):
            im = im.resize((SCREEN_W, SCREEN_H), Image.Resampling.LANCZOS)
        shots[name] = im
        boxes[name] = info["boxes"]

    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    # Exact timeline summing to 19.5s (585 frames @ 30 fps <= 20.0s hard cap):
    #   0.0 -  2.0s (2.0s): Intro title card + live mobile UI preview (t=1s checked here)
    #   2.0 -  7.0s (5.0s): Langkah 1 - Warfarin + Aspirin selected in Drug Pair Composer
    #   7.0 - 12.0s (5.0s): Langkah 2 - Tap Run -> Score 94.0% + Risk Label (t=9s checked here) + Top-3 86-class mechanisms
    #  12.0 - 17.0s (5.0s): Langkah 3 - Elderly High-Risk preset -> Predict -> Multimodal result + layperson card + disclaimer
    #  17.0 - 19.5s (2.5s): Endcard - Mandatory disclaimer + ONNX CPU note (t=18s checked here)
    segments: list[tuple[str, float, float]] = [
        ("intro",        2.0, 0.00),
        ("s1_warfarin",  1.1, 0.25),
        ("s1_aspirin",   1.1, 0.20),
        ("s1_selected",  2.8, 0.20),
        ("s2_tap_run",   1.1, 0.25),
        ("s2_result",    1.9, 0.25),
        ("s2_mech",      2.0, 0.28),
        ("s3_elderly",   1.5, 0.25),
        ("s3_tap_run",   0.9, 0.20),
        ("s3_multimodal",2.6, 0.25),
        ("endcard",      2.5, 0.30),
    ]

    total_sec = sum(d for _, d, _ in segments)
    total_frames = int(round(total_sec * FPS))
    print(f"Rendering {total_frames} frames ({total_sec:.2f}s @ {FPS} fps, {W}x{H})...")

    step3_disclaimer = "Bobot tahap 2 dari literatur - belum divalidasi klinis"

    def render_segment_frame(seg_id: str, local_t: float, dur: float, global_t: float) -> Image.Image:
        p = min(1.0, local_t / max(dur, 1e-6))

        if seg_id == "intro":
            return render_intro_frame(shots["01_initial"], p)

        if seg_id == "endcard":
            return render_endcard_frame(shots["10_result_multimodal_top"], p)

        canvas = GRADIENT_BG.copy().convert("RGBA")
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        # --- STEP 1 (2-7s): Warfarin + Aspirin in Drug Pair Composer ---
        if seg_id == "s1_warfarin":
            place_phone_screen(canvas, shots["02_type_warfarin"])
            draw_top_step_pill(overlay, "Langkah 1 · Pilih Pasangan Obat", TEAL_BRIGHT)
            r_a = union_rects(
                map_box(boxes["02_type_warfarin"]["#slotA"]),
                map_box(boxes["02_type_warfarin"]["#listA"]),
            )
            draw_highlight_box(overlay, r_a, TEAL_MID, global_t)
            tx, ty = box_center(boxes["02_type_warfarin"]["#listA .combo-option"])
            tap_p = (p - 0.55) / 0.45 if p >= 0.55 else None
            draw_touch_tap(overlay, tx, ty, tap_p)
            draw_bottom_caption(overlay, "Cari & pilih Compound A: Warfarin", accent=TEAL_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s1_aspirin":
            place_phone_screen(canvas, shots["03_type_aspirin"])
            draw_top_step_pill(overlay, "Langkah 1 · Pilih Pasangan Obat", TEAL_BRIGHT)
            r_b = union_rects(
                map_box(boxes["03_type_aspirin"]["#slotB"]),
                map_box(boxes["03_type_aspirin"]["#listB"]),
            )
            draw_highlight_box(overlay, r_b, TEAL_MID, global_t)
            tx, ty = box_center(boxes["03_type_aspirin"]["#listB .combo-option"])
            tap_p = (p - 0.55) / 0.45 if p >= 0.55 else None
            draw_touch_tap(overlay, tx, ty, tap_p)
            draw_bottom_caption(overlay, "Cari & pilih Compound B: Aspirin", accent=TEAL_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s1_selected":
            place_phone_screen(canvas, shots["04_both_selected"])
            draw_top_step_pill(overlay, "Langkah 1 · Pilih Pasangan Obat", TEAL_BRIGHT)
            r_pair = union_rects(
                map_box(boxes["04_both_selected"]["#slotA"]),
                map_box(boxes["04_both_selected"]["#slotB"]),
            )
            draw_highlight_box(overlay, r_pair, TEAL_BRIGHT, global_t, pad=8)
            draw_bottom_caption(overlay, "Warfarin + Aspirin terpilih di Drug Pair Composer", accent=TEAL_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        # --- STEP 2 (7-12s): Tap Run Prediction -> Score + Risk Label + Top-3 86-class ---
        if seg_id == "s2_tap_run":
            place_phone_screen(canvas, shots["05_before_predict_unimodal"])
            draw_top_step_pill(overlay, "Langkah 2 · Prediksi GNN (86 Kelas)", RED_BRIGHT)
            r_btn = map_box(boxes["05_before_predict_unimodal"]["#runBtn"])
            draw_highlight_box(overlay, r_btn, RED_BRIGHT, global_t, pad=6)
            tx, ty = box_center(boxes["05_before_predict_unimodal"]["#runBtn"])
            mv = ease_in_out(min(1.0, p / 0.50))
            cx = W * 0.5 + (tx - W * 0.5) * mv
            cy = ty - 160 * (1.0 - mv)
            tap_p = (p - 0.55) / 0.45 if p >= 0.55 else None
            draw_touch_tap(overlay, cx, cy, tap_p)
            draw_bottom_caption(overlay, "Klik Run Interaction Analysis (Drugs Only)", accent=RED_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s2_result":
            place_phone_screen(canvas, shots["06_result_unimodal_top"])
            draw_top_step_pill(overlay, "Langkah 2 · Prediksi GNN (86 Kelas)", RED_BRIGHT)
            r_score = union_rects(
                map_box(boxes["06_result_unimodal_top"]["#resBadges"]),
                map_box(boxes["06_result_unimodal_top"][".gauge-wrap"]),
            )
            draw_highlight_box(overlay, r_score, RED_HIGH, global_t, pad=8)
            draw_bottom_caption(overlay, "Skor peluang 94,0% · Label risiko: Contraindicated", accent=RED_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s2_mech":
            place_phone_screen(canvas, shots["07_result_unimodal_mech"])
            draw_top_step_pill(overlay, "Langkah 2 · Top-3 Mekanisme 86 Kelas", TEAL_BRIGHT)
            r_mech = map_box(boxes["07_result_unimodal_mech"]["article:has(#mechPanelTitle)"])
            draw_highlight_box(overlay, r_mech, TEAL_MID, global_t, pad=4)
            draw_bottom_caption(overlay, "Top-3 mekanisme 86 kelas: TDC Type 6 (93,5%)", accent=TEAL_BRIGHT)
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        # --- STEP 3 (12-17s): Elderly High-Risk Preset -> Multimodal + Layperson Result ---
        if seg_id == "s3_elderly":
            place_phone_screen(canvas, shots["08_patient_elderly_filled"])
            draw_top_step_pill(overlay, "Langkah 3 · Konteks Klinis Pasien", AMBER_BORDER)
            r_pat = union_rects(
                map_box(boxes["08_patient_elderly_filled"]["#presetElderly"]),
                map_box(boxes["08_patient_elderly_filled"][".lab-grid"]),
            )
            draw_highlight_box(overlay, r_pat, AMBER_BORDER, global_t, pad=6)
            draw_bottom_caption(
                overlay,
                step3_disclaimer,
                accent=AMBER_BORDER,
                bg=(30, 22, 10),
                text_color=AMBER_LIGHT,
                font=F_BOTTOM_SM,
            )
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s3_tap_run":
            place_phone_screen(canvas, shots["09_before_predict_multimodal"])
            draw_top_step_pill(overlay, "Langkah 3 · Prediksi Ulang Multimodal", AMBER_BORDER)
            r_btn = map_box(boxes["09_before_predict_multimodal"]["#runBtn"])
            draw_highlight_box(overlay, r_btn, AMBER_BORDER, global_t, pad=6)
            tx, ty = box_center(boxes["09_before_predict_multimodal"]["#runBtn"])
            tap_p = (p - 0.45) / 0.55 if p >= 0.45 else None
            draw_touch_tap(overlay, tx, ty, tap_p)
            draw_bottom_caption(
                overlay,
                step3_disclaimer,
                accent=AMBER_BORDER,
                bg=(30, 22, 10),
                text_color=AMBER_LIGHT,
                font=F_BOTTOM_SM,
            )
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        if seg_id == "s3_multimodal":
            place_phone_screen(canvas, shots["10_result_multimodal_top"])
            draw_top_step_pill(overlay, "Langkah 3 · Hasil Multimodal & Awam", RED_BRIGHT)
            r_mm = union_rects(
                map_box(boxes["10_result_multimodal_top"]["#resBadges"]),
                map_box(boxes["10_result_multimodal_top"][".gauge-wrap"]),
            )
            draw_highlight_box(overlay, r_mm, AMBER_BORDER, global_t, pad=6)
            draw_layperson_mobile_card(overlay)
            draw_bottom_caption(
                overlay,
                step3_disclaimer,
                accent=AMBER_BORDER,
                bg=(30, 22, 10),
                text_color=AMBER_LIGHT,
                font=F_BOTTOM_SM,
            )
            return Image.alpha_composite(canvas, overlay).convert("RGB")

        raise ValueError(f"Unknown segment: {seg_id}")

    # Precompute segment spans
    seg_spans: list[tuple[str, float, float, float]] = []
    cur_t = 0.0
    for seg_id, dur, xfade in segments:
        seg_spans.append((seg_id, cur_t, dur, xfade))
        cur_t += dur

    frame_idx = 0
    for s_i, (seg_id, start_t, dur, xfade) in enumerate(seg_spans):
        n_frames = int(round(dur * FPS))
        xfade_frames = int(round(xfade * FPS))
        prev_span = seg_spans[s_i - 1] if s_i > 0 else None

        for f in range(n_frames):
            frame_idx += 1
            local_t = f / FPS
            global_t = start_t + local_t
            img = render_segment_frame(seg_id, local_t, dur, global_t)

            if prev_span is not None and xfade_frames > 0 and f < xfade_frames:
                p_id, p_start, p_dur, _ = prev_span
                prev_img = render_segment_frame(p_id, p_dur - 1.0 / FPS, p_dur, p_start + p_dur)
                alpha = ease_in_out((f + 1) / (xfade_frames + 1))
                img = Image.blend(prev_img, img, alpha)

            if seg_id not in ("intro", "endcard"):
                img = draw_progress_bar(img, frame_idx / total_frames)

            out_path = FRAMES_DIR / f"frame{frame_idx:04d}.png"
            img.save(out_path, format="PNG", compress_level=1)

        print(f"  [{s_i + 1:02d}/{len(seg_spans)}] {seg_id:<14s} ({n_frames:3d} frames, cum={frame_idx:3d}, t={start_t:.1f}-{start_t + dur:.1f}s)")

    print(f"\nDone rendering {frame_idx} frames into {FRAMES_DIR}")


if __name__ == "__main__":
    main()
