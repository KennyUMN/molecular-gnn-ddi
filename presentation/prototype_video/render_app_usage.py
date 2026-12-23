#!/usr/bin/env python3
"""Compose 1280x720 @ 30fps screencast video frames from real PharmaGNN UI screenshots."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
SHOTS_DIR = BASE_DIR / "shots_usage"
FRAMES_DIR = BASE_DIR / "frames_usage"
META_PATH = SHOTS_DIR / "metadata.json"

W, H = 1280, 720
FPS = 30

FONT_PATH = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_REG = 0
FONT_BOLD = 1
FONT_MED = 10

# Palette aligned with PharmaGNN daylight clinical theme
TEAL_DARK = (10, 34, 45)
TEAL_MID = (14, 90, 109)
TEAL_BRIGHT = (20, 148, 168)
SLATE_DARK = (15, 23, 42)
SLATE_MUTED = (148, 163, 184)
WHITE = (255, 255, 255)
AMBER = (217, 119, 6)
AMBER_LIGHT = (254, 243, 199)
AMBER_BORDER = (245, 158, 11)
RED_HIGH = (200, 44, 32)
RED_BRIGHT = (239, 68, 68)
GREEN_SAFE = (22, 128, 90)
CYAN_HL = (14, 116, 144)


def load_font(size: int, weight: int = FONT_REG) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size, index=weight)


F_TITLE = load_font(44, FONT_BOLD)
F_SUB = load_font(22, FONT_REG)
F_OUTRO = load_font(31, FONT_BOLD)
F_EYEBROW = load_font(15, FONT_BOLD)
F_STEP_NUM = load_font(15, FONT_BOLD)
F_STEP_TXT = load_font(18, FONT_BOLD)
F_NOTE_BOLD = load_font(17, FONT_BOLD)
F_NOTE = load_font(16, FONT_MED)
F_CALLOUT_SM = load_font(15, FONT_BOLD)
F_LAY_BADGE = load_font(18, FONT_BOLD)
F_LAY_REASON = load_font(19, FONT_MED)
F_LAY_WARN = load_font(18, FONT_BOLD)
F_CHIP = load_font(15, FONT_MED)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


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
        r = int(10 + ratio * 6)
        g = int(31 + ratio * 24)
        b = int(43 + ratio * 26)
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    # Subtle top and bottom clinical accent rules (no diagrams)
    draw.rectangle([0, 0, W, 6], fill=TEAL_BRIGHT)
    draw.rectangle([0, H - 6, W, H], fill=TEAL_MID)
    return bg


GRADIENT_BG = make_gradient_bg()


def render_title_card(alpha: float = 1.0) -> Image.Image:
    img = GRADIENT_BG.copy().convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Eyebrow pill
    eyebrow = "PHARMAGNN  •  DEMO PENGGUNAAN APLIKASI ASLI"
    eb = d.textbbox((0, 0), eyebrow, font=F_EYEBROW)
    ew = eb[2] - eb[0]
    px = (W - ew) // 2 - 22
    d.rounded_rectangle([px, 190, px + ew + 44, 224], radius=17, fill=(14, 90, 109, 175), outline=(57, 184, 203, 210), width=1)
    d.text(((W - ew) // 2, 198), eyebrow, font=F_EYEBROW, fill=(224, 247, 250, 255))

    # Main required title
    title = "Prototipe Aplikasi PharmaGNN - Cara Pakai"
    tb = d.textbbox((0, 0), title, font=F_TITLE)
    tw = tb[2] - tb[0]
    d.text(((W - tw) // 2, 260), title, font=F_TITLE, fill=(255, 255, 255, 255))

    # Accent divider
    d.rounded_rectangle([(W - 140) // 2, 336, (W + 140) // 2, 342], radius=3, fill=(57, 184, 203, 255))

    # Subtitle
    sub = "Panduan langkah demi langkah langsung dari antarmuka aplikasi web (localhost:8080/mobile)"
    sb = d.textbbox((0, 0), sub, font=F_SUB)
    sw = sb[2] - sb[0]
    d.text(((W - sw) // 2, 368), sub, font=F_SUB, fill=(203, 213, 225, 255))

    # 4 step preview chips
    chips = [
        "1. Pilih Dua Obat",
        "2. Prediksi Unimodal",
        "3. Profil Pasien",
        "4. Hasil Orang Awam",
    ]
    chip_ws = [d.textbbox((0, 0), c, font=F_CHIP)[2] + 34 for c in chips]
    gap = 16
    total_w = sum(chip_ws) + gap * (len(chips) - 1)
    cx = (W - total_w) // 2
    cy = 446
    for c, cw in zip(chips, chip_ws):
        d.rounded_rectangle([cx, cy, cx + cw, cy + 38], radius=19, fill=(15, 23, 42, 185), outline=(71, 85, 105, 200), width=1)
        cb = d.textbbox((0, 0), c, font=F_CHIP)
        d.text((cx + (cw - (cb[2] - cb[0])) // 2, cy + 9), c, font=F_CHIP, fill=(226, 232, 240, 255))
        cx += cw + gap

    if alpha < 1.0:
        # Fade overlay content smoothly
        a_band = overlay.split()[3].point(lambda p: int(p * alpha))
        overlay.putalpha(a_band)

    return Image.alpha_composite(img, overlay).convert("RGB")


def render_outro_card(alpha: float = 1.0) -> Image.Image:
    img = GRADIENT_BG.copy().convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    eyebrow = "PERFORMA INFERENSI & DISCLAIMER EDUKASI"
    eb = d.textbbox((0, 0), eyebrow, font=F_EYEBROW)
    ew = eb[2] - eb[0]
    px = (W - ew) // 2 - 22
    d.rounded_rectangle([px, 168, px + ew + 44, 202], radius=17, fill=(14, 90, 109, 175), outline=(57, 184, 203, 210), width=1)
    d.text(((W - ew) // 2, 176), eyebrow, font=F_EYEBROW, fill=(224, 247, 250, 255))

    # Card container for exact required outro text
    d.rounded_rectangle([130, 232, W - 130, 476], radius=18, fill=(15, 23, 42, 215), outline=(57, 184, 203, 180), width=2)

    outro_text = (
        "ONNX CPU 1 thread: inferensi median ~0,22 ms/pasangan "
        "(tanpa featurization) - prototipe edukasi, bukan perangkat medis"
    )
    lines = wrap_text(d, outro_text, F_OUTRO, W - 340)
    line_h = 48
    total_h = len(lines) * line_h
    start_y = 232 + (244 - total_h) // 2
    for i, line in enumerate(lines):
        lb = d.textbbox((0, 0), line, font=F_OUTRO)
        lw = lb[2] - lb[0]
        d.text(((W - lw) // 2, start_y + i * line_h), line, font=F_OUTRO, fill=(255, 255, 255, 255))

    footer = "PharmaGNN  •  Molecular DDI & Clinical ADE Diagnostics Prototype"
    fb = d.textbbox((0, 0), footer, font=F_NOTE)
    fw = fb[2] - fb[0]
    d.text(((W - fw) // 2, 524), footer, font=F_NOTE, fill=(148, 163, 184, 255))

    if alpha < 1.0:
        a_band = overlay.split()[3].point(lambda p: int(p * alpha))
        overlay.putalpha(a_band)

    return Image.alpha_composite(img, overlay).convert("RGB")


def draw_step_badge(overlay: Image.Image, step_label: str, accent: tuple[int, int, int] = TEAL_MID) -> None:
    """Draw a high-contrast step pill centered cleanly in the empty topbar zone (x=270..930, y=7..49)."""
    d = ImageDraw.Draw(overlay)
    tb = d.textbbox((0, 0), step_label, font=F_STEP_TXT)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]

    dot_space = 22
    pad_x = 22
    pill_w = tw + pad_x * 2 + dot_space
    pill_h = 38
    # Center between brand (ends ~250) and nav (starts ~955) -> center ~602
    x0 = int(602 - pill_w / 2)
    y0 = 9
    x1 = x0 + pill_w
    y1 = y0 + pill_h

    # Drop shadow
    d.rounded_rectangle([x0 + 1, y0 + 2, x1 + 1, y1 + 3], radius=19, fill=(15, 23, 42, 75))
    # Main pill (opaque for zero background bleed)
    d.rounded_rectangle([x0, y0, x1, y1], radius=19, fill=(15, 23, 42, 255), outline=(*accent, 255), width=2)
    # Leading status dot
    d.ellipse([x0 + 16, y0 + 13, x0 + 28, y0 + 25], fill=(*accent, 255))
    # Text
    d.text((x0 + 16 + dot_space, y0 + (pill_h - th) // 2 - 2), step_label, font=F_STEP_TXT, fill=(255, 255, 255, 255))


def draw_highlight_box(
    overlay: Image.Image,
    rect: tuple[float, float, float, float],
    color: tuple[int, int, int],
    t_sec: float,
    pad: int = 5,
    radius: int = 10,
    label: str | None = None,
    label_pos: str = "top-right",
) -> None:
    """Draw a pulsing colored outline rectangle around a real DOM element bounding box."""
    x0, y0, x1, y1 = rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad
    pulse = 0.5 + 0.5 * math.sin(t_sec * 5.2)
    outer_alpha = int(55 + 65 * pulse)
    fill_alpha = int(14 + 14 * pulse)

    d = ImageDraw.Draw(overlay)
    # Soft outer halo
    d.rounded_rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], radius=radius + 3, outline=(*color, outer_alpha), width=4)
    # Very subtle tint fill (keeps underlying real UI crisp)
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=(*color, fill_alpha), outline=(*color, 245), width=3)

    if label:
        lb = d.textbbox((0, 0), label, font=F_CALLOUT_SM)
        lw = lb[2] - lb[0]
        lh = lb[3] - lb[1]
        bw = lw + 20
        bh = lh + 12
        if label_pos == "top-right":
            lx = min(W - bw - 14, max(14, int(x1 - bw)))
            ly = max(62, int(y0 - bh - 6))
        elif label_pos == "top-left":
            lx = max(14, int(x0))
            ly = max(62, int(y0 - bh - 6))
        elif label_pos == "bottom-right":
            lx = min(W - bw - 14, max(14, int(x1 - bw)))
            ly = min(H - bh - 12, int(y1 + 6))
        else:
            lx = max(14, int(x0))
            ly = min(H - bh - 12, int(y1 + 6))

        d.rounded_rectangle([lx, ly, lx + bw, ly + bh], radius=7, fill=(*color, 242))
        d.text((lx + 10, ly + 5), label, font=F_CALLOUT_SM, fill=(255, 255, 255, 255))


def draw_cursor(
    overlay: Image.Image,
    x: float,
    y: float,
    click_progress: float | None = None,
) -> None:
    """Draw a crisp pointer cursor and optional expanding click ripple."""
    d = ImageDraw.Draw(overlay)
    ix, iy = int(round(x)), int(round(y))

    if click_progress is not None and 0.0 <= click_progress <= 1.0:
        r = int(8 + 26 * ease_in_out(click_progress))
        a = int(220 * (1.0 - click_progress))
        d.ellipse([ix - r, iy - r, ix + r, iy + r], outline=(239, 68, 68, a), width=3)
        r2 = int(4 + 14 * ease_in_out(click_progress))
        d.ellipse([ix - r2, iy - r2, ix + r2, iy + r2], fill=(239, 68, 68, int(a * 0.35)))

    # Classic pointer polygon anchored at tip (ix, iy)
    pts = [
        (ix, iy),
        (ix, iy + 24),
        (ix + 6, iy + 19),
        (ix + 10, iy + 28),
        (ix + 14, iy + 26),
        (ix + 10, iy + 17),
        (ix + 17, iy + 17),
    ]
    # Drop shadow
    sh = [(px + 2, py + 2) for px, py in pts]
    d.polygon(sh, fill=(15, 23, 42, 110))
    # White outline + dark slate fill
    d.polygon(pts, fill=(15, 23, 42, 250), outline=(255, 255, 255, 255))
    d.line(pts + [pts[0]], fill=(255, 255, 255, 255), width=2)


def draw_bottom_note(
    overlay: Image.Image,
    text: str,
    accent: tuple[int, int, int] = AMBER_BORDER,
    bg_rgba: tuple[int, int, int, int] = (15, 23, 42, 238),
    text_color: tuple[int, int, int, int] = (254, 243, 199, 255),
    align_right: bool = True,
    y_bottom: int = 706,
) -> None:
    """Draw a high-contrast floating caption/disclaimer pill near the bottom edge."""
    d = ImageDraw.Draw(overlay)
    tb = d.textbbox((0, 0), text, font=F_NOTE_BOLD)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pad_x = 20
    pad_y = 11
    bw = tw + pad_x * 2 + 14
    bh = th + pad_y * 2
    if align_right:
        x1 = W - 20
        x0 = x1 - bw
    else:
        x0 = (W - bw) // 2
        x1 = x0 + bw
    y1 = y_bottom
    y0 = y1 - bh

    d.rounded_rectangle([x0 + 2, y0 + 3, x1 + 2, y1 + 3], radius=10, fill=(15, 23, 42, 95))
    d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(bg_rgba[0], bg_rgba[1], bg_rgba[2], 255), outline=(*accent, 255), width=2)
    # Left accent bar inside pill
    d.rounded_rectangle([x0 + 8, y0 + 8, x0 + 13, y1 - 8], radius=2, fill=(*accent, 255))
    d.text((x0 + 24, y0 + pad_y - 2), text, font=F_NOTE_BOLD, fill=text_color)


def draw_score_delta_callout(overlay: Image.Image, x: int, y: int) -> None:
    """Compact opaque callout tag beside the multimodal score showing 94.0% -> 27.0% shift."""
    d = ImageDraw.Draw(overlay)
    w, h = 296, 52
    d.rounded_rectangle([x + 2, y + 3, x + w + 2, y + h + 3], radius=10, fill=(15, 23, 42, 80))
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=(15, 23, 42, 255), outline=(245, 158, 11, 255), width=2)
    d.text((x + 14, y + 7), "Skor berubah: 94,0% -> 27,0%", font=F_CALLOUT_SM, fill=(254, 243, 199, 255))
    d.text((x + 14, y + 28), "Mode Multimodal ADE (High Risk)", font=F_CHIP, fill=(203, 213, 225, 255))


def draw_layperson_card(overlay: Image.Image) -> None:
    """Floating layperson interpretation overlay below #resClinicalMechanism (leaves score, gauge, and mechanism 100% visible)."""
    d = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = 454, 474, 1258, 704

    # Shadow + fully opaque high-contrast dark slate overlay card (zero text bleed-through)
    d.rounded_rectangle([x0 + 3, y0 + 5, x1 + 3, y1 + 5], radius=16, fill=(15, 23, 42, 125))
    d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=(15, 23, 42, 255), outline=(239, 68, 68, 255), width=3)

    # Top header row: Traffic-light layperson chips (Aman / Hati-hati / BAHAYA)
    chips = [
        ("Aman", False, GREEN_SAFE),
        ("Hati-hati", False, AMBER),
        ("BAHAYA", True, RED_HIGH),
    ]
    cx = x0 + 22
    cy = y0 + 18
    for label, active, col in chips:
        tb = d.textbbox((0, 0), label, font=F_LAY_BADGE)
        tw = tb[2] - tb[0]
        cw = tw + 34
        ch = 38
        if active:
            d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=19, fill=(*col, 255), outline=(254, 202, 202, 255), width=2)
            d.text((cx + 17, cy + 8), label, font=F_LAY_BADGE, fill=(255, 255, 255, 255))
        else:
            d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=19, fill=(30, 41, 59, 255), outline=(71, 85, 105, 255), width=1)
            d.text((cx + 17, cy + 8), label, font=F_LAY_BADGE, fill=(148, 163, 184, 255))
        cx += cw + 12

    right_tag = "Ringkasan untuk Orang Awam"
    rtb = d.textbbox((0, 0), right_tag, font=F_CALLOUT_SM)
    d.text((x1 - 22 - (rtb[2] - rtb[0]), cy + 10), right_tag, font=F_CALLOUT_SM, fill=(148, 163, 184, 255))

    # Divider
    d.line([(x0 + 22, y0 + 68), (x1 - 22, y0 + 68)], fill=(51, 65, 85, 255), width=1)

    # 1-sentence plain Indonesian layperson reason
    reason = (
        "Kombinasi Warfarin dan Aspirin pada pasien lansia berisiko tinggi "
        "memicu perdarahan serius; hindari pemakaian bersamaan tanpa pengawasan dokter."
    )
    lines = wrap_text(d, reason, F_LAY_REASON, (x1 - x0) - 48)
    ry = y0 + 82
    for line in lines:
        d.text((x0 + 24, ry), line, font=F_LAY_REASON, fill=(248, 250, 252, 255))
        ry += 29

    # Mandatory disclaimer strip at bottom of card (opaque amber-brown bar)
    dy0 = y1 - 54
    d.rounded_rectangle([x0 + 18, dy0, x1 - 18, y1 - 14], radius=10, fill=(120, 53, 15, 255), outline=(251, 191, 36, 255), width=2)
    warn_txt = "PERHATIAN:  Prototipe edukasi - bukan pengganti dokter"
    wb = d.textbbox((0, 0), warn_txt, font=F_LAY_WARN)
    ww = wb[2] - wb[0]
    d.text((x0 + ((x1 - x0) - ww) // 2, dy0 + 9), warn_txt, font=F_LAY_WARN, fill=(254, 243, 199, 255))


def draw_progress_bar(img: Image.Image, frac: float) -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 4, W, H], fill=(15, 23, 42))
    d.rectangle([0, H - 4, int(W * max(0.0, min(1.0, frac))), H], fill=TEAL_BRIGHT)
    return img


def box_to_rect(box: dict[str, float]) -> tuple[float, float, float, float]:
    return (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"])


def box_center(box: dict[str, float]) -> tuple[float, float]:
    return (box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)


def union_rects(r1: tuple[float, float, float, float], r2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (min(r1[0], r2[0]), min(r1[1], r2[1]), max(r1[2], r2[2]), max(r1[3], r2[3]))


def main() -> None:
    meta: dict[str, Any] = json.loads(META_PATH.read_text(encoding="utf-8"))
    shots: dict[str, Image.Image] = {}
    boxes: dict[str, dict[str, Any]] = {}
    for name, info in meta["shots"].items():
        shots[name] = Image.open(info["file"]).convert("RGB")
        boxes[name] = info["boxes"]

    # Clean output frames directory
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    # Timeline segments: (id, duration_sec, crossfade_in_sec)
    # Total duration: 40.5 seconds (strictly within 30-45s)
    segments = [
        ("title", 2.5, 0.0),
        ("s1_open", 1.5, 0.30),
        ("s1_type_a", 1.8, 0.12),
        ("s1_sel_a", 1.4, 0.12),
        ("s1_type_b", 1.8, 0.12),
        ("s1_both", 2.0, 0.12),
        ("s2_click", 1.8, 0.28),
        ("s2_load", 1.0, 0.15),
        ("s2_res_top", 3.2, 0.20),
        ("s2_res_mech", 2.8, 0.28),
        ("s3_tab", 1.8, 0.28),
        ("s3_drawer", 1.6, 0.15),
        ("s3_elderly", 2.4, 0.15),
        ("s3_run", 1.6, 0.22),
        ("s3_load", 0.8, 0.15),
        ("s3_res", 3.3, 0.20),
        ("s4_layperson", 5.7, 0.25),
        ("outro", 3.5, 0.35),
    ]

    total_sec = sum(d for _, d, _ in segments)
    total_frames = int(round(total_sec * FPS))
    print(f"Rendering {len(segments)} segments -> {total_frames} frames ({total_sec:.1f}s @ {FPS}fps)")

    def render_segment_frame(seg_id: str, local_t: float, seg_dur: float, global_t: float) -> Image.Image:
        p = max(0.0, min(1.0, local_t / seg_dur))

        if seg_id == "title":
            fade = min(1.0, local_t / 0.45)
            return render_title_card(alpha=ease_in_out(fade))

        if seg_id == "outro":
            fade = min(1.0, local_t / 0.45)
            return render_outro_card(alpha=ease_in_out(fade))

        # All middle segments are anchored on real Playwright UI screenshots
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        # --- STEP 1: Pilih dua obat ---
        if seg_id == "s1_open":
            base = shots["01_initial"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 1: Pilih dua obat", TEAL_BRIGHT)
            draw_highlight_box(overlay, box_to_rect(boxes["01_initial"]["#inputA"]), TEAL_BRIGHT, global_t, pad=4, label="Compound A", label_pos="top-right")
            tx, ty = box_center(boxes["01_initial"]["#inputA"])
            mv = ease_in_out(min(1.0, p / 0.72))
            cx = 640 + (tx - 640) * mv
            cy = 340 + (ty - 340) * mv
            click_p = (p - 0.75) / 0.25 if p >= 0.75 else None
            draw_cursor(overlay, cx, cy, click_p)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s1_type_a":
            base = shots["02_type_warfarin"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 1: Pilih dua obat", TEAL_BRIGHT)
            r_hl = union_rects(
                box_to_rect(boxes["02_type_warfarin"]["#slotA"]),
                box_to_rect(boxes["02_type_warfarin"]["#listA"]),
            )
            draw_highlight_box(overlay, r_hl, TEAL_BRIGHT, global_t, pad=5, label="Pilih Warfarin", label_pos="top-right")
            sx, sy = box_center(boxes["02_type_warfarin"]["#inputA"])
            tx, ty = box_center(boxes["02_type_warfarin"]["#listA .combo-option"])
            mv = ease_in_out(min(1.0, p / 0.65))
            cx = sx + (tx - sx) * mv
            cy = sy + (ty - sy) * mv
            click_p = (p - 0.70) / 0.30 if p >= 0.70 else None
            draw_cursor(overlay, cx, cy, click_p)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s1_sel_a":
            base = shots["03_warfarin_selected"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 1: Pilih dua obat", TEAL_BRIGHT)
            draw_highlight_box(overlay, box_to_rect(boxes["03_warfarin_selected"]["#slotA"]), GREEN_SAFE, global_t, pad=4, label="Warfarin ✓", label_pos="top-right")
            draw_highlight_box(overlay, box_to_rect(boxes["03_warfarin_selected"]["#inputB"]), TEAL_BRIGHT, global_t, pad=4)
            sx, sy = box_center(boxes["02_type_warfarin"]["#listA .combo-option"])
            tx, ty = box_center(boxes["03_warfarin_selected"]["#inputB"])
            mv = ease_in_out(min(1.0, p / 0.70))
            cx = sx + (tx - sx) * mv
            cy = sy + (ty - sy) * mv
            click_p = (p - 0.75) / 0.25 if p >= 0.75 else None
            draw_cursor(overlay, cx, cy, click_p)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s1_type_b":
            base = shots["04_type_aspirin"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 1: Pilih dua obat", TEAL_BRIGHT)
            r_hl = union_rects(
                box_to_rect(boxes["04_type_aspirin"]["#slotB"]),
                box_to_rect(boxes["04_type_aspirin"]["#listB"]),
            )
            draw_highlight_box(overlay, r_hl, TEAL_BRIGHT, global_t, pad=5, label="Pilih Aspirin", label_pos="top-right")
            sx, sy = box_center(boxes["04_type_aspirin"]["#inputB"])
            tx, ty = box_center(boxes["04_type_aspirin"]["#listB .combo-option"])
            mv = ease_in_out(min(1.0, p / 0.65))
            cx = sx + (tx - sx) * mv
            cy = sy + (ty - sy) * mv
            click_p = (p - 0.70) / 0.30 if p >= 0.70 else None
            draw_cursor(overlay, cx, cy, click_p)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s1_both":
            base = shots["05_both_selected"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 1: Pilih dua obat", TEAL_BRIGHT)
            r_both = union_rects(
                box_to_rect(boxes["05_both_selected"]["#slotA"]),
                box_to_rect(boxes["05_both_selected"]["#slotB"]),
            )
            draw_highlight_box(overlay, r_both, GREEN_SAFE, global_t, pad=6, label="Warfarin + Aspirin siap", label_pos="top-right")
            draw_bottom_note(
                overlay,
                "Compound A = Warfarin  +  Compound B = Aspirin (katalog DrugBank + SMILES)",
                accent=TEAL_BRIGHT,
                text_color=(241, 245, 249, 255),
                align_right=True,
                y_bottom=702,
            )
            return Image.alpha_composite(base, overlay).convert("RGB")

        # --- STEP 2: Klik Prediksi - hasil muncul ---
        if seg_id == "s2_click":
            base = shots["06_before_predict_unimodal"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 2: Klik Prediksi - hasil muncul", TEAL_BRIGHT)
            draw_highlight_box(overlay, box_to_rect(boxes["06_before_predict_unimodal"]["#modeUnimodal"]), CYAN_HL, global_t, pad=4, label="Mode: Drugs Only", label_pos="top-left")
            draw_highlight_box(overlay, box_to_rect(boxes["06_before_predict_unimodal"]["#runBtn"]), RED_BRIGHT, global_t, pad=5, label="Klik Prediksi", label_pos="top-right")
            tx, ty = box_center(boxes["06_before_predict_unimodal"]["#runBtn"])
            mv = ease_in_out(min(1.0, p / 0.65))
            cx = 360 + (tx - 360) * mv
            cy = 480 + (ty - 480) * mv
            click_p = (p - 0.68) / 0.32 if p >= 0.68 else None
            draw_cursor(overlay, cx, cy, click_p)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s2_load":
            base = shots["07_loading_unimodal"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 2: Klik Prediksi - hasil muncul", TEAL_BRIGHT)
            draw_highlight_box(overlay, (446, 73, 1264, 575), TEAL_BRIGHT, global_t, pad=4, label="Memproses inferensi GNN...", label_pos="top-right")
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s2_res_top":
            base = shots["08_result_unimodal_top"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 2: Klik Prediksi - hasil muncul", RED_HIGH)
            r_top = union_rects(
                box_to_rect(boxes["08_result_unimodal_top"]["#resBadges"]),
                box_to_rect(boxes["08_result_unimodal_top"]["#resClinicalMechanism"]),
            )
            r_top = (r_top[0] - 4, r_top[1] - 4, 1252, r_top[3] + 4)
            draw_highlight_box(overlay, r_top, RED_HIGH, global_t, pad=5)
            # Place compact tag cleanly between 'Warfarin + Aspirin' and 'Verify f(B, A)'
            d_tag = ImageDraw.Draw(overlay)
            tag_txt = "Skor 94,0% • High Risk • Gauge & Mekanisme"
            tb = d_tag.textbbox((0, 0), tag_txt, font=F_CALLOUT_SM)
            tw = tb[2] - tb[0]
            tx0 = 720
            ty0 = 86
            d_tag.rounded_rectangle([tx0, ty0, tx0 + tw + 22, ty0 + 28], radius=7, fill=(*RED_HIGH, 255))
            d_tag.text((tx0 + 11, ty0 + 5), tag_txt, font=F_CALLOUT_SM, fill=(255, 255, 255, 255))
            draw_bottom_note(
                overlay,
                "Mode Unimodal (Drugs Only): peluang 94,0% • High Risk (Contraindicated)",
                accent=RED_HIGH,
                text_color=(254, 226, 226, 255),
                align_right=True,
                y_bottom=704,
            )
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s2_res_mech":
            base = shots["09_result_unimodal_mech"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 2: Klik Prediksi - hasil muncul", TEAL_BRIGHT)
            r_mech = box_to_rect(boxes["09_result_unimodal_mech"]["article:has(#mechPanelTitle)"])
            draw_highlight_box(overlay, r_mech, TEAL_BRIGHT, global_t, pad=4, label="Mekanisme Top-3 (86 Kelas DrugBank)", label_pos="top-right")
            return Image.alpha_composite(base, overlay).convert("RGB")

        # --- STEP 3: Tambahkan profil pasien ---
        step3_note = "Bobot tahap 2 dari literatur - belum divalidasi klinis"

        if seg_id == "s3_tab":
            base = shots["10_patient_mode_tab"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            draw_highlight_box(overlay, box_to_rect(boxes["10_patient_mode_tab"]["#modeMultimodal"]), AMBER, global_t, pad=5, label="Klik Patient Context", label_pos="top-right")
            tx, ty = box_center(boxes["10_patient_mode_tab"]["#modeMultimodal"])
            mv = ease_in_out(min(1.0, p / 0.65))
            cx = 520 + (tx - 520) * mv
            cy = 340 + (ty - 340) * mv
            click_p = (p - 0.68) / 0.32 if p >= 0.68 else None
            draw_cursor(overlay, cx, cy, click_p)
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s3_drawer":
            base = shots["11_patient_drawer_open"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            draw_highlight_box(overlay, box_to_rect(boxes["11_patient_drawer_open"]["#presetElderly"]), AMBER, global_t, pad=5, label="Pilih Elderly High-Risk", label_pos="top-right")
            sx, sy = box_center(boxes["11_patient_drawer_open"]["#modeMultimodal"])
            tx, ty = box_center(boxes["11_patient_drawer_open"]["#presetElderly"])
            mv = ease_in_out(min(1.0, p / 0.65))
            cx = sx + (tx - sx) * mv
            cy = sy + (ty - sy) * mv
            click_p = (p - 0.68) / 0.32 if p >= 0.68 else None
            draw_cursor(overlay, cx, cy, click_p)
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s3_elderly":
            base = shots["12_patient_elderly_filled"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            r_pat = union_rects(
                box_to_rect(boxes["12_patient_elderly_filled"]["#presetElderly"]),
                box_to_rect(boxes["12_patient_elderly_filled"][".lab-grid"]),
            )
            draw_highlight_box(overlay, r_pat, AMBER, global_t, pad=5)
            # Place preset summary chip in open top-right corner of the panel header (avoids covering title & tabs)
            d_tag = ImageDraw.Draw(overlay)
            tag_txt = "Usia 78 • eGFR 24"
            tb = d_tag.textbbox((0, 0), tag_txt, font=F_CALLOUT_SM)
            tw = tb[2] - tb[0]
            tx0 = 414 - (tw + 20)
            ty0 = 84
            d_tag.rounded_rectangle([tx0, ty0, tx0 + tw + 20, ty0 + 27], radius=7, fill=(*AMBER, 255))
            d_tag.text((tx0 + 10, ty0 + 5), tag_txt, font=F_CALLOUT_SM, fill=(255, 255, 255, 255))
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s3_run":
            base = shots["13_before_predict_multimodal"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            draw_highlight_box(overlay, box_to_rect(boxes["13_before_predict_multimodal"]["#runBtn"]), RED_BRIGHT, global_t, pad=5, label="Prediksi Multimodal", label_pos="top-right")
            tx, ty = box_center(boxes["13_before_predict_multimodal"]["#runBtn"])
            mv = ease_in_out(min(1.0, p / 0.62))
            cx = 220 + (tx - 220) * mv
            cy = 480 + (ty - 480) * mv
            click_p = (p - 0.66) / 0.34 if p >= 0.66 else None
            draw_cursor(overlay, cx, cy, click_p)
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s3_load":
            base = shots["14_loading_multimodal"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            draw_highlight_box(overlay, (446, 73, 1264, 575), AMBER, global_t, pad=4, label="Menghitung ulang dengan profil pasien...", label_pos="top-right")
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        if seg_id == "s3_res":
            base = shots["15_result_multimodal_top"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 3: Tambahkan profil pasien", AMBER)
            r_score = union_rects(
                box_to_rect(boxes["15_result_multimodal_top"]["#resBadges"]),
                box_to_rect(boxes["15_result_multimodal_top"]["#metricStrip"]),
            )
            r_score = (r_score[0] - 4, r_score[1] - 4, 1252, r_score[3] + 4)
            draw_highlight_box(overlay, r_score, AMBER, global_t, pad=5)
            draw_score_delta_callout(overlay, 948, 149)
            draw_bottom_note(overlay, step3_note, accent=AMBER_BORDER, align_right=True, y_bottom=704)
            return Image.alpha_composite(base, overlay).convert("RGB")

        # --- STEP 4: Baca hasil untuk orang awam ---
        if seg_id == "s4_layperson":
            base = shots["15_result_multimodal_top"].copy().convert("RGBA")
            draw_step_badge(overlay, "Langkah 4: Baca hasil untuk orang awam", RED_HIGH)
            r_head = (454, 82, 1256, 464)
            draw_highlight_box(overlay, r_head, RED_HIGH, global_t, pad=4)
            draw_layperson_card(overlay)
            return Image.alpha_composite(base, overlay).convert("RGB")

        raise ValueError(f"Unknown segment: {seg_id}")

    # Pre-compute segment start/end times
    seg_spans: list[tuple[str, float, float, float]] = []
    cur_t = 0.0
    for seg_id, dur, xfade in segments:
        seg_spans.append((seg_id, cur_t, dur, xfade))
        cur_t += dur

    # Render frames sequentially with smooth crossfades at segment boundaries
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

            if seg_id not in ("title", "outro"):
                img = draw_progress_bar(img, frame_idx / total_frames)

            out_path = FRAMES_DIR / f"frame{frame_idx:04d}.png"
            img.save(out_path, format="PNG", compress_level=1)

        print(f"  [{s_i + 1:02d}/{len(seg_spans)}] {seg_id:<14s} ({n_frames:3d} frames, total={frame_idx})")

    print(f"\nDone rendering {frame_idx} frames into {FRAMES_DIR}")


if __name__ == "__main__":
    main()
