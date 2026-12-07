#!/usr/bin/env python3
"""Render PharmaGNN Slide 18 prototype flow video (1280x720, 30fps, 26.0s).

Uses real molecular 2D coordinates, substructure pooling assignments (K=4),
cross-attention weights (4x4), and Stage 1 GNN score (0.837) from
presentation/uas/demo_data.json, plus real Stage 2 patient logit deltas
computed by src/personalization.py.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA_PATH = REPO_ROOT / "presentation" / "uas" / "demo_data.json"
DEMO_POSTER_PATH = REPO_ROOT / "presentation" / "uas_kelas_html" / "demo_poster.png"
OUTPUT_MP4 = REPO_ROOT / "presentation" / "prototype_video" / "pharmagnn_prototype.mp4"
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"

# Output video parameters
OUT_W, OUT_H = 1280, 720
SCALE = 2  # 2x supersampling -> LANCZOS downsample for crisp anti-aliased vectors/type
W, H = OUT_W * SCALE, OUT_H * SCALE
FPS = 30
DURATION = 26.0
TOTAL_FRAMES = int(round(DURATION * FPS))

# Stage boundaries (seconds)
S1_START, S1_END = 0.0, 2.8
S2_START, S2_END = 2.8, 8.6
S3_START, S3_END = 8.6, 12.2
S4_START, S4_END = 12.2, 14.8
S5_START, S5_END = 14.8, 19.0
S6_START, S6_END = 19.0, 23.0
S7_START, S7_END = 23.0, 26.0

# Swiss Modern palette (matching presentation/uas_kelas_html/index.html)
C_BG = (255, 255, 255)
C_SURFACE = (250, 250, 250)
C_GRID = (238, 238, 238)
C_BORDER = (220, 220, 220)
C_INK = (10, 10, 10)
C_INK_MUTED = (69, 69, 69)
C_INK_SOFT = (117, 117, 117)

C_BLUE = (0, 82, 204)
C_BLUE_TINT = (238, 244, 255)
C_BLUE_BORDER = (173, 203, 248)

C_RED = (255, 51, 0)
C_RED_DARK = (184, 34, 0)
C_RED_TINT = (255, 243, 239)
C_RED_BORDER = (255, 189, 173)

C_OCHRE = (229, 160, 0)
C_OCHRE_INK = (138, 92, 0)
C_OCHRE_TINT = (255, 249, 232)
C_OCHRE_BORDER = (242, 210, 132)

C_TEAL = (20, 148, 110)
C_TEAL_TINT = (236, 250, 245)

CLUSTER_COLORS = [
    (0, 82, 204),    # Gugus 1: Bauhaus Blue
    (15, 138, 110),  # Gugus 2: Swiss Teal
    (217, 130, 0),   # Gugus 3: Bauhaus Ochre
    (224, 44, 0),    # Gugus 4: Signal Red
]

FONT_SANS_REG = ("/System/Library/Fonts/HelveticaNeue.ttc", 0)
FONT_SANS_MED = ("/System/Library/Fonts/HelveticaNeue.ttc", 10)
FONT_SANS_BOLD = ("/System/Library/Fonts/HelveticaNeue.ttc", 1)
FONT_SANS_BLACK = ("/System/Library/Fonts/HelveticaNeue.ttc", 9)
FONT_MONO_REG = ("/System/Library/Fonts/Menlo.ttc", 0)
FONT_MONO_BOLD = ("/System/Library/Fonts/Menlo.ttc", 1)

_FONT_CACHE: dict[tuple[str, int, int], ImageFont.FreeTypeFont] = {}
_DEMO_DATA: dict | None = None
_POSTER_CROP: Image.Image | None = None


def s(v: float) -> int:
    return int(round(v * SCALE))


def sf(v: float) -> float:
    return v * SCALE


def font(spec: tuple[str, int], size_1x: int) -> ImageFont.FreeTypeFont:
    key = (spec[0], spec[1], size_1x)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(spec[0], s(size_1x), index=spec[1])
        _FONT_CACHE[key] = f
    return f


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1 = 1.4
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def window(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return clamp((t - t0) / (t1 - t0))


def blend_with_bg(color: tuple[int, int, int], alpha: float, bg: tuple[int, int, int] = C_BG) -> tuple[int, int, int]:
    return lerp_color(bg, color, clamp(alpha))


def load_assets() -> tuple[dict, Image.Image | None]:
    global _DEMO_DATA, _POSTER_CROP
    if _DEMO_DATA is None:
        with open(DEMO_DATA_PATH, "r", encoding="utf-8") as f:
            _DEMO_DATA = json.load(f)
    if _POSTER_CROP is None and DEMO_POSTER_PATH.exists():
        raw = Image.open(DEMO_POSTER_PATH).convert("RGB")
        # Crop cleanly to the top alert card (Warfarin + Aspirin header,
        # exclamation badge, "Berbahaya bila diminum bersamaan", and the
        # Aman / Hati-hati / Bahaya meter) — stops right above the "96 dari 100"
        # line so there is zero numeric mismatch with 0,837 -> 0,917.
        pw, ph = raw.size
        _POSTER_CROP = raw.crop((14, 10, pw - 14, int(ph * 0.415)))
    return _DEMO_DATA, _POSTER_CROP


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    box_1x: tuple[float, float, float, float],
    radius_1x: float = 10,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width_1x: float = 1.5,
) -> None:
    x0, y0, x1, y1 = box_1x
    draw.rounded_rectangle(
        [s(x0), s(y0), s(x1), s(y1)],
        radius=s(radius_1x),
        fill=fill,
        outline=outline,
        width=max(1, s(width_1x)) if outline else 0,
    )


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy_1x: tuple[float, float],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    anchor: str = "la",
) -> None:
    draw.text((s(xy_1x[0]), s(xy_1x[1])), text, font=fnt, fill=fill, anchor=anchor)


def wrap_text(text: str, fnt: ImageFont.FreeTypeFont, max_width_1x: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    max_w = s(max_width_1x)
    for word in words:
        trial = " ".join(cur + [word])
        bbox = fnt.getbbox(trial)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur.append(word)
        else:
            lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    return lines


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy_1x: tuple[float, float],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    max_width_1x: float,
    line_height_1x: float,
) -> float:
    lines = wrap_text(text, fnt, max_width_1x)
    x, y = xy_1x
    for line in lines:
        draw_text(draw, (x, y), line, fnt, fill, anchor="la")
        y += line_height_1x
    return y


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0_1x: tuple[float, float],
    p1_1x: tuple[float, float],
    color: tuple[int, int, int],
    width_1x: float = 2.5,
    head_len_1x: float = 11.0,
    head_half_w_1x: float = 6.0,
    progress: float = 1.0,
) -> None:
    progress = clamp(progress)
    if progress <= 0.01:
        return
    x0, y0 = p0_1x
    x1 = lerp(x0, p1_1x[0], progress)
    y1 = lerp(y0, p1_1x[1], progress)
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    hl = min(head_len_1x, dist * 0.45)
    hw = head_half_w_1x * (hl / head_len_1x)
    sx, sy = x1 - ux * hl * 0.85, y1 - uy * hl * 0.85
    draw.line([s(x0), s(y0), s(sx), s(sy)], fill=color, width=max(1, s(width_1x)))
    px, py = -uy, ux
    tip = (s(x1), s(y1))
    b1 = (s(x1 - ux * hl + px * hw), s(y1 - uy * hl + py * hw))
    b2 = (s(x1 - ux * hl - px * hw), s(y1 - uy * hl - py * hw))
    draw.polygon([tip, b1, b2], fill=color)


def draw_bezier(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
    width_1x: float = 2.0,
    steps: int = 24,
    progress: float = 1.0,
) -> None:
    progress = clamp(progress)
    if progress <= 0.01:
        return
    n = max(2, int(steps * progress))
    pts = []
    for i in range(n + 1):
        u = (i / steps)
        if u > progress:
            u = progress
        mu = 1.0 - u
        x = mu * mu * p0[0] + 2 * mu * u * p1[0] + u * u * p2[0]
        y = mu * mu * p0[1] + 2 * mu * u * p1[1] + u * u * p2[1]
        pts.append((s(x), s(y)))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=max(1, s(width_1x)), joint="curve")


def bezier_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    mu = 1.0 - u
    x = mu * mu * p0[0] + 2 * mu * u * p1[0] + u * u * p2[0]
    y = mu * mu * p0[1] + 2 * mu * u * p1[1] + u * u * p2[1]
    return (x, y)


def draw_chrome(draw: ImageDraw.ImageDraw, t: float, stage_idx: int, footer_text: str, hide_footer: bool = False) -> None:
    # Subtle Swiss background grid
    for gx in range(80, OUT_W, 80):
        draw.line([s(gx), s(68), s(gx), s(OUT_H - 44)], fill=(246, 246, 246), width=s(1))
    for gy in range(120, OUT_H - 44, 80):
        draw.line([s(40), s(gy), s(OUT_W - 40), s(gy)], fill=(246, 246, 246), width=s(1))

    # Top progress bar
    prog = clamp(t / DURATION)
    draw.rectangle([0, 0, W, s(4)], fill=C_BORDER)
    draw.rectangle([0, 0, int(W * prog), s(4)], fill=C_RED)

    # Top header background strip
    draw.rectangle([0, s(4), W, s(66)], fill=C_BG)
    draw.line([s(44), s(66), s(OUT_W - 44), s(66)], fill=C_INK, width=s(2))

    # Brand mark + title
    draw.rectangle([s(44), s(25), s(58), s(39)], fill=C_RED)
    draw_text(draw, (68, 32), "PHARMAGNN", font(FONT_SANS_BOLD, 17), C_INK, anchor="lm")
    draw_text(draw, (186, 32), "|  PROTOTIPE ALUR INFERENSI", font(FONT_SANS_MED, 13), C_INK_SOFT, anchor="lm")

    # 7-step stepper pills on right
    step_labels = ["Obat", "Graf & GATv2", "Cross-Attn", "Skor", "Pasien", "Hasil", "ONNX"]
    rx = OUT_W - 44
    # Compute pill widths from right to left
    pill_specs = []
    for i, lbl in enumerate(step_labels, start=1):
        active = (i == stage_idx)
        text = f"{i}. {lbl}" if active else f"{i}"
        fnt = font(FONT_SANS_BOLD, 11) if active else font(FONT_SANS_MED, 11)
        bb = fnt.getbbox(text)
        tw = (bb[2] - bb[0]) / SCALE
        pw = tw + (20 if active else 14)
        pill_specs.append((i, text, fnt, pw, active))

    total_w = sum(p[3] for p in pill_specs) + 6 * (len(pill_specs) - 1)
    cx = rx - total_w
    for i, text, fnt, pw, active in pill_specs:
        done = i < stage_idx
        if active:
            bg, fg, out = C_RED, (255, 255, 255), None
        elif done:
            bg, fg, out = C_INK, (255, 255, 255), None
        else:
            bg, fg, out = C_SURFACE, C_INK_SOFT, C_BORDER
        draw_rounded_box(draw, (cx, 20, cx + pw, 44), radius_1x=12, fill=bg, outline=out, width_1x=1.2)
        draw_text(draw, (cx + pw / 2, 32), text, fnt, fg, anchor="mm")
        cx += pw + 6

    if not hide_footer:
        draw.rectangle([0, s(OUT_H - 42), W, H], fill=C_BG)
        draw.line([s(44), s(OUT_H - 42), s(OUT_W - 44), s(OUT_H - 42)], fill=C_BORDER, width=s(1.2))
        draw_text(draw, (44, OUT_H - 21), footer_text, font(FONT_SANS_MED, 12), C_INK_MUTED, anchor="lm")
        draw_text(
            draw,
            (OUT_W - 44, OUT_H - 21),
            f"Tahap {stage_idx} / 7  ·  {t:04.1f} dtk",
            font(FONT_MONO_REG, 11),
            C_INK_SOFT,
            anchor="rm",
        )


def map_mol_coords(
    mol: dict,
    box_1x: tuple[float, float, float, float],
    pad_1x: float = 22.0,
) -> list[tuple[float, float]]:
    xs = [a["x"] for a in mol["atoms"]]
    ys = [a["y"] for a in mol["atoms"]]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)
    x0, y0, x1, y1 = box_1x
    avail_w = (x1 - x0) - 2 * pad_1x
    avail_h = (y1 - y0) - 2 * pad_1x
    sc = min(avail_w / span_x, avail_h / span_y)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    mx = (min_x + max_x) / 2.0
    my = (min_y + max_y) / 2.0
    pts = []
    for a in mol["atoms"]:
        px = cx + (a["x"] - mx) * sc
        py = cy - (a["y"] - my) * sc  # invert y for screen coords
        pts.append((px, py))
    return pts


def draw_molecule_graph(
    draw: ImageDraw.ImageDraw,
    mol: dict,
    pts: list[tuple[float, float]],
    accent_color: tuple[int, int, int],
    reveal: float = 1.0,
    pulse_phase: float = -1.0,
    cluster_blend: float = 0.0,
    atom_radius_1x: float = 8.0,
) -> None:
    bonds = mol["bonds"]
    atoms = mol["atoms"]
    assign = mol["assign"]

    # Draw bonds
    for idx, (u, v, btype) in enumerate(bonds):
        b_prog = clamp((reveal * (len(bonds) + 4) - idx * 0.6) / 4.0)
        if b_prog <= 0.02:
            continue
        x0, y0 = pts[u]
        x1, y1 = pts[v]
        ex = lerp(x0, x1, b_prog)
        ey = lerp(y0, y1, b_prog)
        dx, dy = x1 - x0, y1 - y0
        d = max(math.hypot(dx, dy), 1e-3)
        nx, ny = -dy / d, dx / d

        bond_col = (145, 152, 162)
        if pulse_phase >= 0.0:
            bond_col = lerp_color((145, 152, 162), accent_color, 0.35)

        if btype == "DOUBLE":
            off = 2.6
            draw.line([s(x0 + nx * off), s(y0 + ny * off), s(ex + nx * off), s(ey + ny * off)], fill=bond_col, width=s(2.0))
            draw.line([s(x0 - nx * off), s(y0 - ny * off), s(ex - nx * off), s(ey - ny * off)], fill=bond_col, width=s(2.0))
        elif btype == "AROMATIC":
            draw.line([s(x0), s(y0), s(ex), s(ey)], fill=bond_col, width=s(2.6))
            off = 3.0
            draw.line([s(x0 + nx * off), s(y0 + ny * off), s(ex + nx * off), s(ey + ny * off)], fill=lerp_color(bond_col, C_BG, 0.45), width=s(1.2))
        else:
            draw.line([s(x0), s(y0), s(ex), s(ey)], fill=bond_col, width=s(2.3))

        # GATv2 message-passing animated pulse dots along bonds
        if pulse_phase >= 0.0 and b_prog >= 0.99:
            u_pos = (pulse_phase + (idx % 5) * 0.17) % 1.0
            px = lerp(x0, x1, u_pos)
            py = lerp(y0, y1, u_pos)
            pr = 3.2
            draw.ellipse([s(px - pr), s(py - pr), s(px + pr), s(py + pr)], fill=accent_color)

    # Draw atoms
    for idx, atom in enumerate(atoms):
        a_prog = ease_out_back(clamp((reveal * (len(atoms) + 5) - idx * 0.55) / 5.0))
        if a_prog <= 0.05:
            continue
        x, y = pts[idx]
        r = atom_radius_1x * min(a_prog, 1.15)
        is_ox = atom["el"] == "O"
        base_col = C_RED if is_ox else (38, 95, 195)

        if cluster_blend > 0.01:
            cl = max(range(4), key=lambda k: assign[idx][k])
            col = lerp_color(base_col, CLUSTER_COLORS[cl], cluster_blend)
        else:
            col = base_col

        # Soft halo during GATv2 message passing
        if pulse_phase >= 0.0:
            wave = 0.5 + 0.5 * math.sin(pulse_phase * 2.0 * math.pi + idx * 0.7)
            hr = r + 3.5 + 3.0 * wave
            halo_col = blend_with_bg(accent_color, 0.22 + 0.18 * wave)
            draw.ellipse([s(x - hr), s(y - hr), s(x + hr), s(y + hr)], fill=halo_col)

        draw.ellipse(
            [s(x - r), s(y - r), s(x + r), s(y + r)],
            fill=col,
            outline=C_BG,
            width=s(1.8),
        )
        if a_prog >= 0.75:
            draw_text(draw, (x, y + 0.5), atom["el"], font(FONT_SANS_BOLD, 9), (255, 255, 255), anchor="mm")


# ---------------------------------------------------------------------------
# STAGE 1: Warfarin + Aspirin (0.0s - 2.8s)
# ---------------------------------------------------------------------------
def render_stage1(draw: ImageDraw.ImageDraw, t: float) -> None:
    lt = t - S1_START
    draw_chrome(draw, t, 1, "Input pasangan obat: Warfarin (antikoagulan) + Aspirin (antiplatelet)")

    e_head = ease_out_cubic(window(lt, 0.05, 0.55))
    e_left = ease_out_cubic(window(lt, 0.20, 0.85))
    e_plus = ease_out_back(window(lt, 0.55, 1.05))
    e_right = ease_out_cubic(window(lt, 0.35, 1.00))
    e_foot = ease_out_cubic(window(lt, 1.05, 1.55))

    # Section kicker & heading
    y_off = (1.0 - e_head) * 18
    draw_rounded_box(draw, (44, 92 + y_off, 232, 120 + y_off), radius_1x=4, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (138, 106 + y_off), "TAHAP 1 · INPUT OBAT", font(FONT_SANS_BOLD, 12), C_RED_DARK, anchor="mm")
    draw_text(
        draw,
        (44, 134 + y_off),
        "Dua obat diperiksa langsung dari struktur kimianya",
        font(FONT_SANS_BOLD, 31),
        blend_with_bg(C_INK, e_head),
        anchor="la",
    )
    draw_text(
        draw,
        (44, 176 + y_off),
        "Contoh klinis polifarmasi berisiko tinggi: pengencer darah + pereda nyeri / antiplatelet",
        font(FONT_SANS_REG, 16),
        blend_with_bg(C_INK_MUTED, e_head),
        anchor="la",
    )

    # Left Card: Warfarin
    lx_shift = (1.0 - e_left) * -70
    card_y0, card_y1 = 236, 514
    draw_rounded_box(
        draw,
        (64 + lx_shift, card_y0, 566 + lx_shift, card_y1),
        radius_1x=14,
        fill=C_BLUE_TINT,
        outline=C_BLUE,
        width_1x=2.6,
    )
    draw.rectangle([s(64 + lx_shift), s(card_y0 + 18), s(74 + lx_shift), s(card_y1 - 18)], fill=C_BLUE)
    draw_rounded_box(draw, (98 + lx_shift, 266, 212 + lx_shift, 296), radius_1x=6, fill=C_BLUE)
    draw_text(draw, (155 + lx_shift, 281), "OBAT A", font(FONT_SANS_BOLD, 13), (255, 255, 255), anchor="mm")
    draw_text(draw, (536 + lx_shift, 281), "C19H16O4", font(FONT_MONO_BOLD, 14), C_BLUE, anchor="rm")
    draw_text(draw, (98 + lx_shift, 336), "Warfarin", font(FONT_SANS_BOLD, 56), C_INK, anchor="la")
    draw_text(draw, (98 + lx_shift, 412), "Antikoagulan (pengencer darah)", font(FONT_SANS_MED, 19), C_INK_MUTED, anchor="la")
    draw_rounded_box(draw, (98 + lx_shift, 452, 534 + lx_shift, 490), radius_1x=8, fill=C_BG, outline=C_BLUE_BORDER, width_1x=1.2)
    draw_text(draw, (114 + lx_shift, 471), "23 atom berat · 25 ikatan · metabolisme CYP2C9", font(FONT_MONO_REG, 12), C_INK_MUTED, anchor="lm")

    # Center "+" badge
    pr = 38 * max(0.01, e_plus)
    cx, cy = OUT_W / 2.0, (card_y0 + card_y1) / 2.0
    draw.ellipse([s(cx - pr), s(cy - pr), s(cx + pr), s(cy + pr)], fill=C_INK)
    if e_plus > 0.3:
        pw = 16 * min(1.0, e_plus)
        draw.line([s(cx - pw), s(cy), s(cx + pw), s(cy)], fill=(255, 255, 255), width=s(5))
        draw.line([s(cx), s(cy - pw), s(cx), s(cy + pw)], fill=(255, 255, 255), width=s(5))

    # Right Card: Aspirin
    rx_shift = (1.0 - e_right) * 70
    draw_rounded_box(
        draw,
        (714 + rx_shift, card_y0, 1216 + rx_shift, card_y1),
        radius_1x=14,
        fill=C_RED_TINT,
        outline=C_RED,
        width_1x=2.6,
    )
    draw.rectangle([s(714 + rx_shift), s(card_y0 + 18), s(724 + rx_shift), s(card_y1 - 18)], fill=C_RED)
    draw_rounded_box(draw, (748 + rx_shift, 266, 862 + rx_shift, 296), radius_1x=6, fill=C_RED)
    draw_text(draw, (805 + rx_shift, 281), "OBAT B", font(FONT_SANS_BOLD, 13), (255, 255, 255), anchor="mm")
    draw_text(draw, (1186 + rx_shift, 281), "C9H8O4", font(FONT_MONO_BOLD, 14), C_RED_DARK, anchor="rm")
    draw_text(draw, (748 + rx_shift, 336), "Aspirin", font(FONT_SANS_BOLD, 56), C_INK, anchor="la")
    draw_text(draw, (748 + rx_shift, 412), "Antiplatelet / pereda nyeri (NSAID)", font(FONT_SANS_MED, 19), C_INK_MUTED, anchor="la")
    draw_rounded_box(draw, (748 + rx_shift, 452, 1184 + rx_shift, 490), radius_1x=8, fill=C_BG, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (764 + rx_shift, 471), "13 atom berat · 13 ikatan · penghambat COX-1", font(FONT_MONO_REG, 12), C_INK_MUTED, anchor="lm")

    # Bottom bridge banner
    if e_foot > 0.02:
        fy = 556 + (1.0 - e_foot) * 20
        draw_rounded_box(
            draw,
            (220, fy, OUT_W - 220, fy + 62),
            radius_1x=10,
            fill=C_SURFACE,
            outline=blend_with_bg(C_INK, e_foot),
            width_1x=1.8,
        )
        draw_text(
            draw,
            (OUT_W / 2.0, fy + 31),
            "Langkah berikutnya: konversi SMILES menjadi graf molekul & 3 lapis GATv2",
            font(FONT_SANS_BOLD, 16),
            blend_with_bg(C_INK, e_foot),
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# STAGE 2: SMILES -> Molecular Graphs -> 3x GATv2 -> 4 Gugus (2.8s - 8.6s)
# ---------------------------------------------------------------------------
def render_stage2(draw: ImageDraw.ImageDraw, t: float, demo: dict) -> None:
    lt = t - S2_START  # 0.0 -> 5.8s
    # Sub-phases:
    # 2a (0.0 - 1.9): SMILES -> Molecular Graph (atom=titik, ikatan=garis)
    # 2b (1.9 - 4.0): 3 Lapis GATv2 (message passing waves, 0.7s per layer)
    # 2c (4.0 - 5.8): Diringkas jadi 4 gugus (substructure pooling K=4)

    if lt < 1.9:
        sub_tag = "TAHAP 2A · SMILES -> GRAF MOLEKUL"
        sub_title = "SMILES diubah menjadi graf: atom = titik, ikatan = garis"
        footer = "SMILES -> RDKit graf molekul nyata (24 fitur/atom: unsur, muatan, derajat, cincin)"
    elif lt < 4.0:
        layer_num = min(3, int((lt - 1.9) / 0.7) + 1)
        sub_tag = f"TAHAP 2B · SIAMESE GNN (LAPIS {layer_num}/3)"
        sub_title = "Melewati 3 lapis GATv2: tiap atom membaca tetangganya"
        footer = "3x GATv2Layer (64 dim, 4 head, bobot berbagi Siamese antara Warfarin & Aspirin)"
    else:
        sub_tag = "TAHAP 2C · SUBSTRUCTURE POOLING (K = 4)"
        sub_title = "Seluruh atom diringkas menjadi 4 gugus penting per obat"
        footer = "Substructure pooling K=4 meringkas 23 atom Warfarin & 13 atom Aspirin jadi 4 gugus"

    draw_chrome(draw, t, 2, footer)

    # Top title row
    draw_rounded_box(draw, (44, 80, 386, 106), radius_1x=4, fill=C_BLUE_TINT, outline=C_BLUE_BORDER, width_1x=1.2)
    draw_text(draw, (215, 93), sub_tag, font(FONT_SANS_BOLD, 12), C_BLUE, anchor="mm")
    draw_text(draw, (44, 114), sub_title, font(FONT_SANS_BOLD, 25), C_INK, anchor="la")

    # Legend pill on top right: atom=titik, ikatan=garis
    draw_rounded_box(draw, (862, 82, 1236, 138), radius_1x=10, fill=C_SURFACE, outline=C_BORDER, width_1x=1.4)
    draw.ellipse([s(880), s(97), s(896), s(113)], fill=(38, 95, 195))
    draw_text(draw, (904, 105), "C", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
    draw.ellipse([s(930), s(97), s(946), s(113)], fill=C_RED)
    draw_text(draw, (954, 105), "O", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
    draw_text(draw, (982, 105), "Atom = titik", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
    draw.line([s(1080), s(105), s(1110), s(105)], fill=(120, 126, 136), width=s(3))
    draw_text(draw, (1118, 105), "Ikatan = garis", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
    draw_text(draw, (1049, 125), "Graf RDKit nyata · 24 fitur kimia / atom", font(FONT_SANS_REG, 10), C_INK_SOFT, anchor="mm")

    # Left & Right drug boxes
    mols = demo["molecules"]  # [Warfarin, Aspirin]
    panel_boxes = [
        (44, 154, 526, 560, C_BLUE, C_BLUE_TINT, C_BLUE_BORDER, "A", "Warfarin"),
        (754, 154, 1236, 560, C_RED, C_RED_TINT, C_RED_BORDER, "B", "Aspirin"),
    ]

    graph_reveal = ease_out_cubic(window(lt, 0.35, 1.55))
    in_gat = 1.9 <= lt < 4.05
    gat_pulse = ((lt - 1.9) * 1.45) if in_gat else -1.0
    cluster_blend = ease_out_cubic(window(lt, 4.0, 4.7))
    gugus_reveal = ease_out_cubic(window(lt, 4.25, 5.25))

    for idx, (x0, y0, x1, y1, acc, tint, brd, code, name) in enumerate(panel_boxes):
        mol = mols[idx]
        draw_rounded_box(draw, (x0, y0, x1, y1), radius_1x=12, fill=C_BG, outline=brd, width_1x=2.0)

        # Header strip inside card
        draw_rounded_box(draw, (x0 + 12, y0 + 10, x0 + 96, y0 + 36), radius_1x=6, fill=acc)
        draw_text(draw, (x0 + 54, y0 + 23), f"OBAT {code}", font(FONT_SANS_BOLD, 11), (255, 255, 255), anchor="mm")
        draw_text(draw, (x0 + 108, y0 + 23), name, font(FONT_SANS_BOLD, 18), C_INK, anchor="lm")
        draw_text(
            draw,
            (x1 - 14, y0 + 23),
            f"{len(mol['atoms'])} atom · {len(mol['bonds'])} ikatan",
            font(FONT_MONO_REG, 11),
            C_INK_SOFT,
            anchor="rm",
        )

        # SMILES strip
        smiles_prog = ease_out_cubic(window(lt, 0.05, 0.55))
        smi_full = mol["smiles"]
        n_chars = max(1, int(round(len(smi_full) * smiles_prog)))
        draw_rounded_box(draw, (x0 + 12, y0 + 44, x1 - 12, y0 + 74), radius_1x=6, fill=tint, outline=brd, width_1x=1.2)
        draw_text(draw, (x0 + 22, y0 + 59), "SMILES:", font(FONT_MONO_BOLD, 10), acc, anchor="lm")
        draw_text(draw, (x0 + 74, y0 + 59), smi_full[:n_chars], font(FONT_MONO_REG, 10), C_INK, anchor="lm")

        # Arrow SMILES -> Graph
        draw_arrow(draw, ((x0 + x1) / 2, y0 + 78), ((x0 + x1) / 2, y0 + 96), acc, width_1x=2.0, head_len_1x=8, head_half_w_1x=5, progress=window(lt, 0.25, 0.6))

        # Molecular graph area
        graph_box = (x0 + 18, y0 + 98, x1 - 18, y1 - 16)
        pts = map_mol_coords(mol, graph_box, pad_1x=22.0)
        draw_molecule_graph(
            draw,
            mol,
            pts,
            accent_color=acc,
            reveal=graph_reveal,
            pulse_phase=gat_pulse,
            cluster_blend=cluster_blend,
            atom_radius_1x=8.5 if idx == 0 else 10.0,
        )

        # Pooling rays into 4 gugus boxes below card (from cluster weighted centroid)
        if gugus_reveal > 0.02:
            g_y = 590
            g_w = 104
            g_gap = 18
            total_gw = 4 * g_w + 3 * g_gap
            gx_start = (x0 + x1 - total_gw) / 2.0
            for k in range(4):
                gx = gx_start + k * (g_w + g_gap)
                gcx = gx + g_w / 2.0
                # Weighted centroid of atoms belonging to cluster k
                weights = [mol["assign"][a_i][k] ** 2 for a_i in range(len(mol["atoms"]))]
                w_sum = sum(weights) or 1.0
                ax = sum(pts[a_i][0] * weights[a_i] for a_i in range(len(mol["atoms"]))) / w_sum
                ay = sum(pts[a_i][1] * weights[a_i] for a_i in range(len(mol["atoms"]))) / w_sum
                # Start ray gently from bottom edge of graph panel aligned with cluster centroid
                start_x = lerp(ax, gcx, 0.35)
                start_y = y1 - 8
                mid_x = (start_x + gcx) / 2.0
                mid_y = (start_y + g_y) / 2.0 + 4
                draw.ellipse([s(start_x - 3.5), s(start_y - 3.5), s(start_x + 3.5), s(start_y + 3.5)], fill=CLUSTER_COLORS[k])
                draw_bezier(
                    draw,
                    (start_x, start_y),
                    (mid_x, mid_y),
                    (gcx, g_y - 2),
                    color=blend_with_bg(CLUSTER_COLORS[k], 0.82),
                    width_1x=2.2,
                    progress=gugus_reveal,
                )

    # Center Siamese 3x GATv2 column
    cx0, cy0, cx1, cy1 = 548, 174, 732, 540
    draw_rounded_box(draw, (cx0, cy0, cx1, cy1), radius_1x=12, fill=C_SURFACE, outline=C_INK, width_1x=2.0)
    draw_text(draw, (640, cy0 + 24), "SIAMESE ENCODER", font(FONT_SANS_BOLD, 12), C_INK, anchor="mm")
    draw_text(draw, (640, cy0 + 44), "Bobot berbagi A = B", font(FONT_SANS_REG, 11), C_INK_SOFT, anchor="mm")

    active_layer = 0
    if lt >= 1.9:
        active_layer = min(3, int((lt - 1.9) / 0.7) + 1)
    if lt >= 4.0:
        active_layer = 4  # all 3 done

    for li in range(1, 4):
        ly0 = cy0 + 70 + (li - 1) * 78
        ly1 = ly0 + 58
        is_active = (active_layer == li)
        is_done = (active_layer > li)
        if is_active:
            bg, fg, out, sub_fg = C_BLUE, (255, 255, 255), C_BLUE, (215, 232, 255)
        elif is_done:
            bg, fg, out, sub_fg = C_BLUE_TINT, C_BLUE, C_BLUE, C_INK_MUTED
        else:
            bg, fg, out, sub_fg = C_BG, C_INK_SOFT, C_BORDER, C_INK_SOFT
        draw_rounded_box(draw, (cx0 + 16, ly0, cx1 - 16, ly1), radius_1x=8, fill=bg, outline=out, width_1x=2.0 if is_active else 1.4)
        draw_text(draw, (640, ly0 + 21), f"GATv2 · Lapis {li}", font(FONT_SANS_BOLD, 15), fg, anchor="mm")
        draw_text(draw, (640, ly0 + 42), "64 dim · 4 head", font(FONT_MONO_REG, 10), sub_fg, anchor="mm")
        if li < 3:
            draw_arrow(draw, (640, ly1 + 2), (640, ly1 + 18), C_BLUE if is_done or is_active else C_BORDER, width_1x=2.0, head_len_1x=7, head_half_w_1x=4.5)

    # Bottom Pooling block inside center column
    py0, py1 = cy0 + 306, cy1 - 14
    pool_on = lt >= 4.0
    draw_rounded_box(
        draw,
        (cx0 + 16, py0, cx1 - 16, py1),
        radius_1x=8,
        fill=C_RED if pool_on else C_BG,
        outline=C_RED if pool_on else C_BORDER,
        width_1x=2.0 if pool_on else 1.4,
    )
    draw_text(draw, (640, py0 + 16), "Pooling -> 4 Gugus", font(FONT_SANS_BOLD, 13), (255, 255, 255) if pool_on else C_INK_SOFT, anchor="mm")
    draw_text(draw, (640, py0 + 34), "K = 4 substruktur", font(FONT_MONO_REG, 10), (255, 224, 214) if pool_on else C_INK_SOFT, anchor="mm")

    # Side arrows linking Siamese encoder <-> graphs during GATv2
    if lt >= 1.9:
        arr_p = ease_out_cubic(window(lt, 1.9, 2.25))
        draw_arrow(draw, (548, 340), (528, 340), C_BLUE, width_1x=2.2, head_len_1x=8, head_half_w_1x=5, progress=arr_p)
        draw_arrow(draw, (732, 340), (752, 340), C_RED, width_1x=2.2, head_len_1x=8, head_half_w_1x=5, progress=arr_p)

    # Bottom 4 Gugus pills for Warfarin (left) & Aspirin (right)
    if gugus_reveal > 0.02:
        for idx, (x0, x1, code) in enumerate([(44, 526, "A"), (754, 1236, "B")]):
            g_w = 104
            g_gap = 18
            total_gw = 4 * g_w + 3 * g_gap
            gx_start = (x0 + x1 - total_gw) / 2.0
            for k in range(4):
                p_k = ease_out_back(window(lt, 4.35 + k * 0.14, 4.85 + k * 0.14))
                if p_k <= 0.05:
                    continue
                gx = gx_start + k * (g_w + g_gap)
                gy = 590 + (1.0 - min(1.0, p_k)) * 22
                col = CLUSTER_COLORS[k]
                draw_rounded_box(draw, (gx, gy, gx + g_w, gy + 64), radius_1x=10, fill=C_BG, outline=col, width_1x=2.4)
                draw.rectangle([s(gx + 10), s(gy + 10), s(gx + 22), s(gy + 22)], fill=col)
                draw_text(draw, (gx + 30, gy + 16), f"Gugus {code}{k+1}", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
                draw_text(draw, (gx + g_w / 2, gy + 44), "vektor 64-d", font(FONT_MONO_REG, 10), C_INK_SOFT, anchor="mm")

        # Center summary pill between the two 4-gugus rows
        draw_rounded_box(draw, (552, 598, 728, 646), radius_1x=10, fill=C_INK)
        draw_text(draw, (640, 615), "4 Gugus A & 4 Gugus B", font(FONT_SANS_BOLD, 12), (255, 255, 255), anchor="mm")
        draw_text(draw, (640, 634), "Siap untuk cross-attention", font(FONT_SANS_REG, 10), (210, 210, 210), anchor="mm")


# ---------------------------------------------------------------------------
# STAGE 3: Cross-Attention (A <-> B) + Symmetric Fusion (8.6s - 12.2s)
# ---------------------------------------------------------------------------
def render_stage3(draw: ImageDraw.ImageDraw, t: float, demo: dict) -> None:
    lt = t - S3_START  # 0.0 -> 3.6s
    draw_chrome(draw, t, 3, "Cross-attention dua arah antar 4 gugus A & B lalu penggabungan simetris f(A, B) = f(B, A)")

    cross = demo["cross"]  # 4x4 real weights

    e_nodes = ease_out_cubic(window(lt, 0.05, 0.55))
    e_arcs = ease_out_cubic(window(lt, 0.35, 1.55))
    e_heat = ease_out_cubic(window(lt, 0.90, 1.65))
    e_fus = ease_out_cubic(window(lt, 1.25, 2.00))
    e_sym = ease_out_cubic(window(lt, 1.65, 2.25))

    # Header
    draw_rounded_box(draw, (44, 82, 396, 108), radius_1x=4, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (220, 95), "TAHAP 3 · CROSS-ATTENTION & FUSION SIMETRIS", font(FONT_SANS_BOLD, 11), C_RED_DARK, anchor="mm")
    draw_text(draw, (44, 118), "Gugus A dan B saling mencocokkan, lalu digabung secara simetris", font(FONT_SANS_BOLD, 25), C_INK, anchor="la")

    # Left panel: Cross-attention bipartite graph
    draw_rounded_box(draw, (44, 168, 724, 646), radius_1x=14, fill=C_BG, outline=C_BORDER, width_1x=1.8)
    draw_text(draw, (68, 192), "Cross-Attention Dua Arah (4 x 4 Gugus)", font(FONT_SANS_BOLD, 17), C_INK, anchor="lm")
    draw_text(draw, (700, 192), "Bobot nyata model PharmaGNN", font(FONT_MONO_REG, 11), C_INK_SOFT, anchor="rm")

    # Node coordinates
    a_x, b_x = 148, 560
    ys = [262, 344, 426, 508]

    # Column labels
    draw_rounded_box(draw, (76, 214, 220, 238), radius_1x=6, fill=C_BLUE_TINT, outline=C_BLUE_BORDER, width_1x=1.2)
    draw_text(draw, (148, 226), "Warfarin (Gugus A)", font(FONT_SANS_BOLD, 11), C_BLUE, anchor="mm")
    draw_rounded_box(draw, (488, 214, 632, 238), radius_1x=6, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (560, 226), "Aspirin (Gugus B)", font(FONT_SANS_BOLD, 11), C_RED_DARK, anchor="mm")

    # Draw weighted cross-attention arcs (16 connections)
    max_w = max(max(row) for row in cross)
    min_w = min(min(row) for row in cross)
    for i in range(4):
        for j in range(4):
            w = cross[i][j]
            norm = (w - min_w) / max(max_w - min_w, 1e-6)
            arc_p = ease_out_cubic(window(lt, 0.35 + (i * 4 + j) * 0.04, 1.15 + (i * 4 + j) * 0.04))
            if arc_p <= 0.02:
                continue
            p0 = (a_x + 62, ys[i])
            p2 = (b_x - 62, ys[j])
            bend = (i - j) * 14
            p1 = ((p0[0] + p2[0]) / 2.0, (p0[1] + p2[1]) / 2.0 + bend)
            is_strong = w >= 0.285
            col = lerp_color((226, 228, 232), C_RED if is_strong else (120, 148, 200), 0.25 + 0.75 * norm)
            lw = 1.2 + 3.4 * (norm ** 1.4)
            draw_bezier(draw, p0, p1, p2, color=col, width_1x=lw, progress=arc_p)

            # Traveling attention particles along top-4 strongest arcs
            if is_strong and arc_p > 0.95:
                u_f = (lt * 0.95 + i * 0.27 + j * 0.19) % 1.0
                px, py = bezier_point(p0, p1, p2, u_f)
                draw.ellipse([s(px - 4.2), s(py - 4.2), s(px + 4.2), s(py + 4.2)], fill=C_RED)
                # Reverse direction particle (bidirectional)
                u_b = 1.0 - ((lt * 0.85 + i * 0.41 + j * 0.13) % 1.0)
                bx, by = bezier_point(p0, p1, p2, u_b)
                draw.ellipse([s(bx - 3.2), s(by - 3.2), s(bx + 3.2), s(by + 3.2)], fill=C_BLUE)

    # Draw A1..A4 and B1..B4 nodes
    for k in range(4):
        shift = (1.0 - e_nodes) * 24
        col = CLUSTER_COLORS[k]
        # Warfarin node Ak
        draw_rounded_box(draw, (a_x - 62 - shift, ys[k] - 24, a_x + 62 - shift, ys[k] + 24), radius_1x=10, fill=C_BG, outline=col, width_1x=2.4)
        draw.ellipse([s(a_x - 48 - shift), s(ys[k] - 8), s(a_x - 32 - shift), s(ys[k] + 8)], fill=col)
        draw_text(draw, (a_x - 22 - shift, ys[k] - 6), f"Gugus A{k+1}", font(FONT_SANS_BOLD, 13), C_INK, anchor="lm")
        draw_text(draw, (a_x - 22 - shift, ys[k] + 11), "Warfarin", font(FONT_SANS_REG, 10), C_INK_SOFT, anchor="lm")

        # Aspirin node Bk
        draw_rounded_box(draw, (b_x - 62 + shift, ys[k] - 24, b_x + 62 + shift, ys[k] + 24), radius_1x=10, fill=C_BG, outline=col, width_1x=2.4)
        draw.ellipse([s(b_x - 48 + shift), s(ys[k] - 8), s(b_x - 32 + shift), s(ys[k] + 8)], fill=col)
        draw_text(draw, (b_x - 22 + shift, ys[k] - 6), f"Gugus B{k+1}", font(FONT_SANS_BOLD, 13), C_INK, anchor="lm")
        draw_text(draw, (b_x - 22 + shift, ys[k] + 11), "Aspirin", font(FONT_SANS_REG, 10), C_INK_SOFT, anchor="lm")

    # Compact real attention matrix strip at bottom of left panel
    if e_heat > 0.02:
        hy = 556
        draw_rounded_box(draw, (68, hy, 700, 628), radius_1x=8, fill=C_SURFACE, outline=C_BORDER, width_1x=1.2)
        draw_text(draw, (84, hy + 22), "Matriks Bobot Cross-Attention (puncak: A4 <-> B1 = 0,313)", font(FONT_SANS_BOLD, 12), C_INK, anchor="lm")
        draw_text(draw, (84, hy + 46), "Setiap gugus Warfarin menimbang relevansinya terhadap 4 gugus Aspirin", font(FONT_SANS_REG, 11), C_INK_MUTED, anchor="lm")
        # Mini 4x4 heatmap cells on right of strip
        hx0 = 548
        cell = 14
        for r in range(4):
            for c in range(4):
                norm = (cross[r][c] - min_w) / max(max_w - min_w, 1e-6)
                cc = lerp_color(C_RED_TINT, C_RED, norm * e_heat)
                draw.rectangle(
                    [s(hx0 + c * (cell + 2)), s(hy + 7 + r * (cell + 1)), s(hx0 + c * (cell + 2) + cell), s(hy + 7 + r * (cell + 1) + cell - 1)],
                    fill=cc,
                )
        draw_text(draw, (634, hy + 36), "4x4\nnyata", font(FONT_MONO_BOLD, 10), C_RED_DARK, anchor="lm")

    # Connecting arrow -> Fusion Simetris
    draw_arrow(draw, (728, 396), (784, 396), C_RED, width_1x=3.5, head_len_1x=13, head_half_w_1x=7, progress=e_fus)

    # Right panel: Fusion Simetris
    if e_fus > 0.02:
        fx_shift = (1.0 - e_fus) * 40
        fx0, fy0, fx1, fy1 = 792 + fx_shift, 168, 1236 + fx_shift, 646
        draw_rounded_box(draw, (fx0, fy0, fx1, fy1), radius_1x=14, fill=C_RED_TINT, outline=C_RED, width_1x=2.6)
        draw_rounded_box(draw, (fx0 + 22, fy0 + 22, fx0 + 206, fy0 + 50), radius_1x=6, fill=C_RED)
        draw_text(draw, (fx0 + 114, fy0 + 36), "FUSION SIMETRIS", font(FONT_SANS_BOLD, 13), (255, 255, 255), anchor="mm")

        draw_text(draw, (fx0 + 22, fy0 + 72), "Urutan obat ditukar,", font(FONT_SANS_BOLD, 24), C_INK, anchor="la")
        draw_text(draw, (fx0 + 22, fy0 + 102), "hasil tetap sama persis", font(FONT_SANS_BOLD, 24), C_RED_DARK, anchor="la")

        # Formula box (Menlo supports ⊙ and − cleanly!)
        draw_rounded_box(draw, (fx0 + 22, fy0 + 148, fx1 - 22, fy0 + 242), radius_1x=10, fill=C_BG, outline=C_INK, width_1x=2.0)
        draw_text(draw, (fx0 + 38, fy0 + 174), "Representasi Gabungan Simetris:", font(FONT_SANS_MED, 12), C_INK_SOFT, anchor="lm")
        draw_text(draw, (fx0 + 222, fy0 + 212), "[ zA ⊙ zB , |zA − zB| ]", font(FONT_MONO_BOLD, 21), C_INK, anchor="mm")

        # Symmetry guarantee badge
        if e_sym > 0.02:
            draw_rounded_box(draw, (fx0 + 22, fy0 + 266, fx1 - 22, fy0 + 344), radius_1x=10, fill=C_BG, outline=C_RED_BORDER, width_1x=1.6)
            draw_text(draw, (fx0 + 222, fy0 + 292), "f(Warfarin, Aspirin) = f(Aspirin, Warfarin)", font(FONT_SANS_BOLD, 15), C_INK, anchor="mm")
            draw_text(draw, (fx0 + 222, fy0 + 322), "f(A, B) = f(B, A) · Dijamin secara matematis", font(FONT_MONO_BOLD, 12), C_RED_DARK, anchor="mm")

        # MLP Classifier head box
        draw_rounded_box(draw, (fx0 + 22, fy0 + 370, fx1 - 22, fy1 - 22), radius_1x=10, fill=C_INK)
        draw_text(draw, (fx0 + 222, fy0 + 398), "MLP Classifier Head (118.021 param total)", font(FONT_SANS_BOLD, 13), (255, 255, 255), anchor="mm")
        draw_text(draw, (fx0 + 222, fy0 + 428), "512 → 128 → 64 → 1 (logit interaksi)", font(FONT_MONO_BOLD, 13), (255, 196, 180), anchor="mm")


# ---------------------------------------------------------------------------
# STAGE 4: Output Skor 0,837 (12.2s - 14.8s)
# ---------------------------------------------------------------------------
def render_stage4(draw: ImageDraw.ImageDraw, t: float) -> None:
    lt = t - S4_START  # 0.0 -> 2.6s
    draw_chrome(draw, t, 4, "Output tahap 1 (model GNN molekuler): probabilitas interaksi Warfarin + Aspirin = 0,837")

    e_card = ease_out_cubic(window(lt, 0.05, 0.55))
    e_count = ease_out_cubic(window(lt, 0.25, 1.45))
    e_bar = ease_out_cubic(window(lt, 0.35, 1.65))
    e_meta = ease_out_cubic(window(lt, 1.15, 1.75))

    # Top title
    draw_rounded_box(draw, (44, 86, 368, 114), radius_1x=4, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (206, 100), "TAHAP 4 · SKOR MOLEKULER (TAHAP 1 GNN)", font(FONT_SANS_BOLD, 11), C_RED_DARK, anchor="mm")
    draw_text(draw, (44, 128), "Keluar probabilitas interaksi dari struktur kimia", font(FONT_SANS_BOLD, 30), C_INK, anchor="la")

    # Left compact pipeline summary card
    draw_rounded_box(draw, (44, 198, 404, 622), radius_1x=14, fill=C_SURFACE, outline=C_BORDER, width_1x=1.8)
    draw_text(draw, (72, 232), "Ringkasan Jalur Tahap 1", font(FONT_SANS_BOLD, 18), C_INK, anchor="lm")

    steps = [
        ("Warfarin + Aspirin", "2 SMILES -> 2 graf molekul", C_BLUE),
        ("3x GATv2 (Siamese)", "Ekstraksi lingkungan atom", C_BLUE),
        ("4 Gugus per Obat", "Substructure pooling K=4", C_BLUE),
        ("Cross-Attn + Fusion", "f(A, B) = f(B, A) simetris", C_RED),
    ]
    for idx, (st_title, st_sub, col) in enumerate(steps):
        sy = 276 + idx * 80
        draw_rounded_box(draw, (72, sy, 376, sy + 62), radius_1x=10, fill=C_BG, outline=col, width_1x=1.8)
        draw.rectangle([s(72), s(sy + 12), s(80), s(sy + 50)], fill=col)
        draw_text(draw, (96, sy + 22), st_title, font(FONT_SANS_BOLD, 15), C_INK, anchor="lm")
        draw_text(draw, (96, sy + 44), st_sub, font(FONT_SANS_REG, 12), C_INK_SOFT, anchor="lm")

    # Arrow -> Hero Score Card
    draw_arrow(draw, (414, 410), (476, 410), C_RED, width_1x=4.0, head_len_1x=14, head_half_w_1x=8, progress=e_card)

    # Hero Score Card (Right)
    hx0, hy0, hx1, hy1 = 486, 198, 1236, 622
    draw_rounded_box(draw, (hx0, hy0, hx1, hy1), radius_1x=16, fill=C_BG, outline=C_RED, width_1x=3.0)
    draw_rounded_box(draw, (hx0 + 14, hy0 + 10, hx1 - 14, hy0 + 18), radius_1x=4, fill=C_RED)

    draw_text(draw, (hx0 + 38, hy0 + 44), "SKOR INTERAKSI MOLEKULER (PHARMAGNN)", font(FONT_SANS_BOLD, 14), C_INK_SOFT, anchor="lm")
    draw_rounded_box(draw, (hx1 - 246, hy0 + 28, hx1 - 34, hy0 + 60), radius_1x=16, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.2)
    draw_text(draw, (hx1 - 140, hy0 + 44), "Warfarin + Aspirin", font(FONT_SANS_BOLD, 13), C_RED_DARK, anchor="mm")

    # Giant animated number: 0,837
    val = 0.837 * e_count
    score_str = f"{val:.3f}".replace(".", ",")
    draw_text(draw, (hx0 + 38, hy0 + 178), score_str, font(FONT_SANS_BOLD, 136), C_RED, anchor="lm")
    draw_text(draw, (hx0 + 430, hy0 + 160), "dari 1,000", font(FONT_SANS_MED, 22), C_INK_SOFT, anchor="lm")
    draw_text(draw, (hx0 + 430, hy0 + 196), "Probabilitas interaksi tinggi", font(FONT_SANS_BOLD, 17), C_INK, anchor="lm")
    draw_text(draw, (hx0 + 430, hy0 + 222), "(murni dari struktur kimia)", font(FONT_SANS_REG, 14), C_INK_MUTED, anchor="lm")

    # Animated horizontal probability gauge
    gx0, gy0, gx1, gy1 = hx0 + 38, hy0 + 278, hx1 - 38, hy0 + 312
    draw_rounded_box(draw, (gx0, gy0, gx1, gy1), radius_1x=10, fill=(238, 240, 244))
    fill_x = gx0 + (gx1 - gx0) * (0.837 * e_bar)
    if fill_x > gx0 + 14:
        draw_rounded_box(draw, (gx0, gy0, fill_x, gy1), radius_1x=10, fill=C_RED)
    # Threshold marker at 0.5
    mid_x = (gx0 + gx1) / 2.0
    draw.line([s(mid_x), s(gy0 - 8), s(mid_x), s(gy1 + 8)], fill=C_INK, width=s(2))
    draw_text(draw, (gx0, gy1 + 18), "0,000", font(FONT_MONO_REG, 12), C_INK_SOFT, anchor="la")
    draw_text(draw, (mid_x, gy1 + 18), "0,500", font(FONT_MONO_REG, 12), C_INK_MUTED, anchor="ma")
    draw_text(draw, (gx1, gy1 + 18), "1,000", font(FONT_MONO_REG, 12), C_INK_SOFT, anchor="ra")

    # Logit readout pill at bottom of hero card
    if e_meta > 0.02:
        draw_rounded_box(draw, (hx0 + 38, hy1 - 68, hx1 - 38, hy1 - 22), radius_1x=10, fill=C_SURFACE, outline=C_BORDER, width_1x=1.4)
        draw_text(
            draw,
            (hx0 + 56, hy1 - 45),
            "Logit dasar Tahap 1 = +1,635   →   σ(+1,635) = 0,837",
            font(FONT_MONO_BOLD, 14),
            blend_with_bg(C_INK, e_meta),
            anchor="lm",
        )
        draw_text(
            draw,
            (hx1 - 56, hy1 - 45),
            "Checkpoint cold-start",
            font(FONT_SANS_MED, 12),
            blend_with_bg(C_INK_SOFT, e_meta),
            anchor="rm",
        )


# ---------------------------------------------------------------------------
# STAGE 5: Patient Profile -> Small Logit Deltas (14.8s - 19.0s)
# ---------------------------------------------------------------------------
def render_stage5(draw: ImageDraw.ImageDraw, t: float) -> None:
    lt = t - S5_START  # 0.0 -> 4.2s
    draw_chrome(draw, t, 5, "Tahap 2: Penyesuaian profil pasien (belum divalidasi klinis) ditambahkan sebagai delta logit kecil")

    # Exact required label badge
    draw_rounded_box(draw, (44, 82, 524, 114), radius_1x=6, fill=C_OCHRE_TINT, outline=C_OCHRE, width_1x=1.8)
    draw_text(
        draw,
        (284, 98),
        "Penyesuaian profil pasien (belum divalidasi klinis)",
        font(FONT_SANS_BOLD, 14),
        C_OCHRE_INK,
        anchor="mm",
    )
    draw_text(
        draw,
        (44, 126),
        "Konteks pasien masuk sebagai delta logit kecil di atas skor GNN",
        font(FONT_SANS_BOLD, 26),
        C_INK,
        anchor="la",
    )

    # Left panel: Stage 1 anchor
    draw_rounded_box(draw, (44, 180, 344, 488), radius_1x=14, fill=C_BLUE_TINT, outline=C_BLUE, width_1x=2.2)
    draw_text(draw, (70, 212), "TAHAP 1 · SKOR GNN", font(FONT_SANS_BOLD, 12), C_BLUE, anchor="lm")
    draw_text(draw, (70, 238), "Warfarin + Aspirin", font(FONT_SANS_BOLD, 19), C_INK, anchor="lm")
    draw_text(draw, (194, 326), "0,837", font(FONT_SANS_BOLD, 68), C_BLUE, anchor="mm")
    draw_rounded_box(draw, (70, 386, 318, 462), radius_1x=10, fill=C_BG, outline=C_BLUE_BORDER, width_1x=1.4)
    draw_text(draw, (194, 412), "Logit dasar (struktur)", font(FONT_SANS_MED, 12), C_INK_SOFT, anchor="mm")
    draw_text(draw, (194, 440), "logit(0,837) = +1,635", font(FONT_MONO_BOLD, 15), C_INK, anchor="mm")

    # Plus icon between left & center
    draw.ellipse([s(364), s(310), s(412), s(358)], fill=C_OCHRE)
    draw.line([s(376), s(334), s(400), s(334)], fill=(255, 255, 255), width=s(4))
    draw.line([s(388), s(322), s(388), s(346)], fill=(255, 255, 255), width=s(4))

    # Right panel: 3 Patient Profile Delta Cards
    draw_rounded_box(draw, (432, 180, 1236, 488), radius_1x=14, fill=C_OCHRE_TINT, outline=C_OCHRE, width_1x=2.2)
    draw_text(draw, (460, 210), "PROFIL PASIEN · DELTA LOGIT KECIL (ADITIF)", font(FONT_SANS_BOLD, 13), C_OCHRE_INK, anchor="lm")
    draw_text(draw, (1208, 210), "Penyesuaian profil pasien (belum divalidasi klinis)", font(FONT_SANS_BOLD, 12), C_OCHRE_INK, anchor="rm")

    factors = [
        ("1. Usia >=65", "Contoh pasien: 72 tahun (lansia)", "+0,434", 0.434, 0.25),
        ("2. Fungsi ginjal / eGFR", "Contoh: eGFR 52 mL/min (menurun ringan)", "+0,106", 0.106, 0.85),
        ("3. Genotipe CYP", "Contoh: CYP2C9 *1/*3 (intermediate metabolizer)", "+0,225", 0.225, 1.45),
    ]
    for idx, (fname, fdesc, d_str, d_val, t0) in enumerate(factors):
        ep = ease_out_cubic(window(lt, t0, t0 + 0.55))
        if ep <= 0.02:
            continue
        fy0 = 236 + idx * 80
        fy1 = fy0 + 68
        sx = (1.0 - ep) * 32
        draw_rounded_box(draw, (460 + sx, fy0, 1208 + sx, fy1), radius_1x=10, fill=C_BG, outline=C_OCHRE_BORDER, width_1x=1.6)
        draw_text(draw, (482 + sx, fy0 + 23), fname, font(FONT_SANS_BOLD, 17), C_INK, anchor="lm")
        draw_text(draw, (482 + sx, fy0 + 47), fdesc, font(FONT_SANS_REG, 12), C_INK_MUTED, anchor="lm")

        # Small visual delta bar (scaled relative to 1.635 base logit so it visibly looks small!)
        bx0, bx1 = 870 + sx, 1054 + sx
        by0, by1 = fy0 + 22, fy0 + 46
        draw_rounded_box(draw, (bx0, by0, bx1, by1), radius_1x=6, fill=(242, 242, 242))
        bw = (bx1 - bx0) * (d_val / 1.635) * ep
        draw_rounded_box(draw, (bx0, by0, bx0 + max(10, bw), by1), radius_1x=6, fill=C_OCHRE)

        draw_rounded_box(draw, (1070 + sx, fy0 + 16, 1192 + sx, fy0 + 52), radius_1x=8, fill=C_OCHRE_TINT, outline=C_OCHRE, width_1x=1.4)
        draw_text(draw, (1131 + sx, fy0 + 34), f"Δ {d_str}", font(FONT_MONO_BOLD, 14), C_OCHRE_INK, anchor="mm")

    # Bottom stacked logit bar: Base + Small Delta -> Adjusted Score
    e_sum = ease_out_cubic(window(lt, 2.05, 3.05))
    draw_rounded_box(draw, (44, 510, 1236, 650), radius_1x=14, fill=C_BG, outline=C_INK, width_1x=2.0)
    draw_text(draw, (72, 536), "PENJUMLAHAN RUANG LOGIT", font(FONT_SANS_BOLD, 12), C_INK_SOFT, anchor="lm")
    draw_text(
        draw,
        (72, 560),
        "logit_akhir = +1,635 (molekul)  +  0,764 (Δ profil pasien)  =  +2,400   →   σ(+2,400) = 0,917",
        font(FONT_MONO_BOLD, 14),
        C_INK,
        anchor="lm",
    )

    # Stacked proportional bar (base 1.635 vs delta 0.764 out of 3.0 max scale)
    sx0, sy0, sx1, sy1 = 72, 586, 1018, 626
    draw_rounded_box(draw, (sx0, sy0, sx1, sy1), radius_1x=8, fill=(238, 240, 244))
    max_logit = 3.0
    base_w = (sx1 - sx0) * (1.635 / max_logit)
    delta_w = (sx1 - sx0) * (0.764 / max_logit) * e_sum
    draw_rounded_box(draw, (sx0, sy0, sx0 + base_w, sy1), radius_1x=8, fill=C_BLUE)
    draw_text(draw, (sx0 + base_w / 2, (sy0 + sy1) / 2), "Logit Molekul +1,635", font(FONT_SANS_BOLD, 12), (255, 255, 255), anchor="mm")
    if delta_w > 12:
        draw.rectangle([s(sx0 + base_w - 6), s(sy0), s(sx0 + base_w + delta_w), s(sy1)], fill=C_OCHRE)
        if e_sum > 0.45:
            draw_text(draw, (sx0 + base_w + delta_w / 2, (sy0 + sy1) / 2), "Δ +0,764", font(FONT_SANS_BOLD, 12), C_INK, anchor="mm")

    # Right pill showing updated score
    adj_score = lerp(0.837, 0.917, e_sum)
    draw_rounded_box(draw, (1040, 574, 1212, 634), radius_1x=10, fill=C_RED)
    draw_text(draw, (1126, 592), "Skor disesuaikan", font(FONT_SANS_MED, 11), (255, 224, 214), anchor="mm")
    draw_text(draw, (1126, 616), f"{adj_score:.3f}".replace(".", ","), font(FONT_SANS_BOLD, 22), (255, 255, 255), anchor="mm")


# ---------------------------------------------------------------------------
# STAGE 6: Final Output HATI-HATI/BAHAYA + 1-sentence reason + mandatory footnote (19.0s - 23.0s)
# ---------------------------------------------------------------------------
def render_stage6(img: Image.Image, draw: ImageDraw.ImageDraw, t: float, poster: Image.Image | None) -> None:
    lt = t - S6_START  # 0.0 -> 4.0s
    draw_chrome(draw, t, 6, "", hide_footer=True)

    e_alert = ease_out_cubic(window(lt, 0.05, 0.55))
    e_needle = ease_out_cubic(window(lt, 0.45, 1.35))
    e_reason = ease_out_cubic(window(lt, 0.70, 1.30))
    e_phone = ease_out_cubic(window(lt, 0.35, 1.00))

    # Left main alert card
    ax0, ay0, ax1, ay1 = 44, 86, 870, 616
    draw_rounded_box(draw, (ax0, ay0, ax1, ay1), radius_1x=16, fill=C_RED_TINT, outline=C_RED_DARK, width_1x=3.0)
    draw.rectangle([s(ax0), s(ay0 + 20), s(ax0 + 10), s(ay1 - 20)], fill=C_RED)

    # Top metadata pills
    draw_rounded_box(draw, (ax0 + 34, ay0 + 26, ax0 + 250, ay0 + 58), radius_1x=16, fill=C_BG, outline=C_RED_BORDER, width_1x=1.4)
    draw_text(draw, (ax0 + 142, ay0 + 42), "Warfarin + Aspirin", font(FONT_SANS_BOLD, 14), C_INK, anchor="mm")
    draw_text(
        draw,
        (ax1 - 30, ay0 + 42),
        "GNN: 0,837  ·  +Profil pasien: 0,917",
        font(FONT_MONO_BOLD, 13),
        C_RED_DARK,
        anchor="rm",
    )

    # Exclamation icon + giant HATI-HATI / BAHAYA badge
    ir = 34 * max(0.01, ease_out_back(window(lt, 0.10, 0.60)))
    icx, icy = ax0 + 72, ay0 + 122
    draw.ellipse([s(icx - ir), s(icy - ir), s(icx + ir), s(icy + ir)], fill=C_RED_DARK)
    if ir > 15:
        draw.rectangle([s(icx - 4), s(icy - 17), s(icx + 4), s(icy + 4)], fill=(255, 255, 255))
        draw.ellipse([s(icx - 4.5), s(icy + 10), s(icx + 4.5), s(icy + 19)], fill=(255, 255, 255))

    draw_text(draw, (ax0 + 124, ay0 + 92), "HASIL AKHIR PERINGATAN RISIKO", font(FONT_SANS_BOLD, 13), C_RED_DARK, anchor="la")
    draw_text(
        draw,
        (ax0 + 124, ay0 + 114),
        "HATI-HATI / BAHAYA",
        font(FONT_SANS_BOLD, 50),
        blend_with_bg(C_RED_DARK, e_alert, C_RED_TINT),
        anchor="la",
    )

    # 3-zone risk meter (Aman | Hati-hati | Bahaya)
    mx0, my0, mx1, my1 = ax0 + 36, ay0 + 206, ax1 - 36, ay0 + 234
    mw = mx1 - mx0
    z1 = mx0 + mw * 0.34
    z2 = mx0 + mw * 0.67
    draw_rounded_box(draw, (mx0, my0, z1 + 8, my1), radius_1x=12, fill=(138, 198, 178))
    draw.rectangle([s(z1), s(my0), s(z2), s(my1)], fill=(230, 192, 102))
    draw_rounded_box(draw, (z2 - 8, my0, mx1, my1), radius_1x=12, fill=(214, 128, 114))
    draw.rectangle([s(z1), s(my0), s(z2), s(my1)], fill=(230, 192, 102))

    # Animated needle
    needle_x = lerp(mx0 + 20, mx0 + mw * 0.917, e_needle)
    draw_rounded_box(draw, (needle_x - 6, my0 - 8, needle_x + 6, my1 + 8), radius_1x=4, fill=C_INK, outline=C_BG, width_1x=2.0)

    draw_text(draw, (mx0, my1 + 14), "Aman", font(FONT_SANS_MED, 13), C_INK_MUTED, anchor="la")
    draw_text(draw, ((mx0 + mx1) / 2, my1 + 14), "Hati-hati", font(FONT_SANS_MED, 13), C_INK_MUTED, anchor="ma")
    draw_text(draw, (mx1, my1 + 14), "Bahaya", font(FONT_SANS_BOLD, 13), C_RED_DARK, anchor="ra")

    # 1-sentence concise clinical reason box
    ry0 = ay0 + 286
    draw_rounded_box(draw, (ax0 + 34, ry0, ax1 - 34, ay1 - 30), radius_1x=12, fill=C_BG, outline=C_RED_BORDER, width_1x=1.6)
    draw_text(draw, (ax0 + 54, ry0 + 26), "ALASAN SINGKAT", font(FONT_SANS_BOLD, 12), C_RED_DARK, anchor="lm")
    reason_text = (
        "Kombinasi pengencer darah (Warfarin) dan antiplatelet (Aspirin) meningkatkan risiko "
        "perdarahan serius, terutama pada pasien usia >=65 tahun, gangguan fungsi ginjal, "
        "atau varian genotipe CYP2C9 — segera konsultasikan ke dokter atau apoteker."
    )
    draw_wrapped(
        draw,
        (ax0 + 54, ry0 + 48),
        reason_text,
        font(FONT_SANS_MED, 19),
        blend_with_bg(C_INK, e_reason),
        max_width_1x=(ax1 - ax0) - 108,
        line_height_1x=28,
    )

    # Right phone frame with real demo_poster.png crop
    px_shift = (1.0 - e_phone) * 40
    px0, py0, px1, py1 = 900 + px_shift, 86, 1236 + px_shift, 616
    draw_rounded_box(draw, (px0, py0, px1, py1), radius_1x=28, fill=(22, 22, 24), outline=C_INK, width_1x=2.0)
    # Phone speaker notch
    draw_rounded_box(draw, ((px0 + px1) / 2 - 42, py0 + 12, (px0 + px1) / 2 + 42, py0 + 22), radius_1x=5, fill=(56, 56, 62))
    # Inner screen
    sx0, sy0, sx1, sy1 = px0 + 16, py0 + 34, px1 - 16, py1 - 56
    draw_rounded_box(draw, (sx0, sy0, sx1, sy1), radius_1x=16, fill=(252, 251, 248))

    if poster is not None:
        inner_w = s(sx1 - sx0 - 16)
        inner_h = s(sy1 - sy0 - 90)
        pw, ph = poster.size
        ratio = min(inner_w / pw, inner_h / ph)
        nw, nh = max(1, int(pw * ratio)), max(1, int(ph * ratio))
        resized = poster.resize((nw, nh), Image.Resampling.LANCZOS)
        paste_x = s(sx0) + (s(sx1 - sx0) - nw) // 2
        paste_y = s(sy0 + 14)
        img.paste(resized, (paste_x, paste_y))

        # Bottom summary strip inside phone screen matching our exact pipeline numbers
        cap_y0 = (paste_y + nh) / SCALE + 14
        cap_y1 = sy1 - 14
        cap_cy = (cap_y0 + cap_y1) / 2.0
        draw_rounded_box(draw, (sx0 + 12, cap_y0, sx1 - 12, cap_y1), radius_1x=10, fill=C_RED_TINT, outline=C_RED_BORDER, width_1x=1.4)
        draw_text(draw, ((sx0 + sx1) / 2, cap_cy - 24), "STATUS: HATI-HATI / BAHAYA", font(FONT_SANS_BOLD, 11), C_RED_DARK, anchor="mm")
        draw_text(draw, ((sx0 + sx1) / 2, cap_cy + 1), "Skor GNN: 0,837  ->  0,917", font(FONT_MONO_BOLD, 13), C_INK, anchor="mm")
        draw_text(draw, ((sx0 + sx1) / 2, cap_cy + 24), "Profil: Usia >=65 · eGFR · CYP2C9", font(FONT_SANS_MED, 11), C_INK_MUTED, anchor="mm")

    draw_text(draw, ((px0 + px1) / 2, py1 - 28), "Cuplikan UI Prototipe", font(FONT_SANS_BOLD, 13), (225, 225, 230), anchor="mm")

    # Mandatory high-contrast footnote banner across full bottom width
    draw.rectangle([0, s(634), W, H], fill=(18, 18, 20))
    draw.rectangle([0, s(634), s(10), H], fill=C_RED)
    draw_text(
        draw,
        (30, 661),
        "CATATAN KAKI WAJIB",
        font(FONT_SANS_BOLD, 11),
        (255, 130, 96),
        anchor="lm",
    )
    draw_text(
        draw,
        (30, 689),
        "Prototipe edukasi - bukan pengganti dokter. Bobot tahap 2 dari literatur, belum divalidasi klinis.",
        font(FONT_SANS_BOLD, 18),
        (255, 255, 255),
        anchor="lm",
    )


# ---------------------------------------------------------------------------
# STAGE 7: Closing Card ONNX CPU 1 Thread (23.0s - 26.0s)
# ---------------------------------------------------------------------------
def render_stage7(draw: ImageDraw.ImageDraw, t: float) -> None:
    lt = t - S7_START  # 0.0 -> 3.0s
    draw_chrome(draw, t, 7, "PharmaGNN · Prototipe edukasi - bukan pengganti dokter · Benchmark inferensi ONNX CPU 1 thread")

    e_main = ease_out_cubic(window(lt, 0.05, 0.65))
    e_tiles = ease_out_cubic(window(lt, 0.45, 1.15))

    y_off = (1.0 - e_main) * 18

    # Main Swiss hero closing frame
    draw_rounded_box(draw, (64, 114 + y_off, OUT_W - 64, 372 + y_off), radius_1x=16, fill=C_INK)
    draw_rounded_box(draw, (82, 126 + y_off, OUT_W - 82, 134 + y_off), radius_1x=4, fill=C_RED)

    draw_rounded_box(draw, (104, 152 + y_off, 434, 182 + y_off), radius_1x=6, fill=(36, 36, 40), outline=(90, 90, 96), width_1x=1.2)
    draw_text(draw, (269, 167 + y_off), "KARTU PENUTUP · BENCHMARK INFERENSI", font(FONT_SANS_BOLD, 12), (255, 150, 122), anchor="mm")

    # Exact required text verbatim
    closing_line = "ONNX CPU 1 thread: median ~0,22 ms/pasangan, p95 ~0,32 ms (inferensi saja, tanpa featurization)"
    draw_wrapped(
        draw,
        (104, 208 + y_off),
        closing_line,
        font(FONT_SANS_BOLD, 34),
        (255, 255, 255),
        max_width_1x=OUT_W - 208,
        line_height_1x=46,
    )

    # Three crisp supporting Swiss stat tiles
    tiles = [
        ("~0,22 ms", "Median / pasangan", "ONNX Runtime · CPU 1 thread", C_BLUE, C_BLUE_TINT, C_BLUE_BORDER),
        ("~0,32 ms", "Persentil 95 (p95)", "Stabil tanpa GPU khusus", C_RED, C_RED_TINT, C_RED_BORDER),
        ("Inferensi saja", "Tanpa featurization", "Di luar parsing SMILES / RDKit", C_INK, C_SURFACE, C_BORDER),
    ]
    tw = 362
    gap = 33
    tx0 = 64
    for idx, (big, sub1, sub2, acc, tint, brd) in enumerate(tiles):
        tp = ease_out_cubic(window(lt, 0.40 + idx * 0.16, 0.95 + idx * 0.16))
        if tp <= 0.02:
            continue
        ty = 408 + (1.0 - tp) * 24
        x0 = tx0 + idx * (tw + gap)
        draw_rounded_box(draw, (x0, ty, x0 + tw, ty + 204), radius_1x=14, fill=tint, outline=brd, width_1x=2.0)
        draw.rectangle([s(x0), s(ty + 18), s(x0 + 8), s(ty + 186)], fill=acc)
        draw_text(draw, (x0 + 30, ty + 62), big, font(FONT_SANS_BOLD, 42 if idx < 2 else 34), acc, anchor="lm")
        draw_text(draw, (x0 + 30, ty + 124), sub1, font(FONT_SANS_BOLD, 18), C_INK, anchor="lm")
        draw_text(draw, (x0 + 30, ty + 154), sub2, font(FONT_SANS_REG, 14), C_INK_MUTED, anchor="lm")


def render_frame_task(args: tuple[int, str]) -> str:
    frame_idx, out_dir = args
    demo, poster = load_assets()
    t = frame_idx / FPS

    img = Image.new("RGB", (W, H), C_BG)
    draw = ImageDraw.Draw(img)

    if t < S1_END:
        render_stage1(draw, t)
    elif t < S2_END:
        render_stage2(draw, t, demo)
    elif t < S3_END:
        render_stage3(draw, t, demo)
    elif t < S4_END:
        render_stage4(draw, t)
    elif t < S5_END:
        render_stage5(draw, t)
    elif t < S6_END:
        render_stage6(img, draw, t, poster)
    else:
        render_stage7(draw, t)

    # Subtle 0.18s fade-in at start & 0.25s clean hold at end
    if t < 0.18:
        a = clamp(t / 0.18)
        white = Image.new("RGB", (W, H), C_BG)
        img = Image.blend(white, img, a)

    out_img = img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
    out_path = os.path.join(out_dir, f"frame_{frame_idx:04d}.png")
    out_img.save(out_path, format="PNG", compress_level=1)
    return out_path


def main() -> None:
    OUTPUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    save_previews = "--previews" in sys.argv
    preview_dir = OUTPUT_MP4.parent / "_previews"

    tmp_dir = tempfile.mkdtemp(prefix="pharmagnn_frames_")
    try:
        workers = min(8, os.cpu_count() or 4)
        print(f"Rendering {TOTAL_FRAMES} frames ({DURATION:.1f}s @ {FPS}fps, {OUT_W}x{OUT_H}) using {workers} workers...")
        tasks = [(i, tmp_dir) for i in range(TOTAL_FRAMES)]
        with mp.Pool(processes=workers) as pool:
            for done, _ in enumerate(pool.imap_unordered(render_frame_task, tasks, chunksize=12), start=1):
                if done % 150 == 0 or done == TOTAL_FRAMES:
                    print(f"  rendered {done}/{TOTAL_FRAMES} frames", flush=True)

        if save_previews:
            preview_dir.mkdir(parents=True, exist_ok=True)
            # Save representative keyframe from every single stage + sub-stage
            key_secs = [1.5, 4.0, 5.8, 7.9, 10.6, 13.8, 17.8, 21.5, 24.8]
            for sec in key_secs:
                idx = min(TOTAL_FRAMES - 1, int(round(sec * FPS)))
                src = os.path.join(tmp_dir, f"frame_{idx:04d}.png")
                dst = preview_dir / f"preview_{sec:04.1f}s.png"
                shutil.copy2(src, dst)
            print(f"Saved {len(key_secs)} preview PNGs to {preview_dir}")

        cmd = [
            FFMPEG_BIN,
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            os.path.join(tmp_dir, "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUTPUT_MP4),
        ]
        print("Encoding MP4 with ffmpeg...")
        subprocess.run(cmd, check=True)
        print(f"Done: {OUTPUT_MP4} ({OUTPUT_MP4.stat().st_size:,} bytes)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
