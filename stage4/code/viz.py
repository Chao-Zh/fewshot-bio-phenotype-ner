# -*- coding: utf-8 -*-
"""极简 SVG 折线图/柱状图生成，可选同时输出 PNG。

SVG 是主产物（无依赖、可直接进 md/浏览器）；PNG 是给 docx 用的——python-docx 不支持
内嵌 SVG，而 reportlab 的 PNG 后端要 cairo（Windows 上装不上），所以 PNG 走 matplotlib。
matplotlib 缺席时自动降级：只出 SVG，不影响任何指标计算。
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

PALETTE = ["#185FA5", "#BA7517", "#0F6E56", "#A32D2D", "#534AB7", "#5F5E5A"]
TEXT = "#2C2C2A"
MUTED = "#888780"
GRID = "#E3E1DA"
AXIS = "#B4B2A9"


def _nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    if hi <= lo:
        hi = lo + 1e-9
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def line_chart(path: str, series: Sequence[Tuple[str, Sequence[float], Sequence[float]]],
               title: str = "", xlabel: str = "", ylabel: str = "",
               width: int = 720, height: int = 400, ylim: Optional[Tuple[float, float]] = None,
               xlim: Optional[Tuple[float, float]] = None) -> str:
    """series: [(label, xs, ys), ...]"""
    ml, mr, mt, mb = 64, 132, 40, 52
    pw, ph = width - ml - mr, height - mt - mb
    xs_all = [x for _, xs, _ in series for x in xs]
    ys_all = [y for _, _, ys in series for y in ys if y == y]
    if not xs_all or not ys_all:
        raise ValueError("empty series")
    x0, x1 = xlim or (min(xs_all), max(xs_all))
    y0, y1 = ylim or (min(ys_all), max(ys_all))
    if y1 == y0:
        y1 = y0 + 1e-6
    pad = (y1 - y0) * 0.08
    y0, y1 = y0 - pad, y1 + pad
    x0, x1 = (x0, x1) if x1 > x0 else (x0, x0 + 1e-6)

    def px(x):
        return ml + (x - x0) / (x1 - x0) * pw

    def py(y):
        return mt + ph - (y - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>']
    if title:
        out.append(f'<text x="{ml}" y="24" font-size="14" font-weight="500" fill="{TEXT}">{_esc(title)}</text>')
    for t in _nice_ticks(y0, y1, 5):
        if not (y0 - 1e-9 <= t <= y1 + 1e-9):
            continue
        out.append(f'<line x1="{ml}" y1="{py(t):.1f}" x2="{ml+pw}" y2="{py(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        lab = f"{t:.3g}"
        out.append(f'<text x="{ml-8}" y="{py(t)+4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{lab}</text>')
    for t in _nice_ticks(x0, x1, 6):
        if not (x0 - 1e-9 <= t <= x1 + 1e-9):
            continue
        out.append(f'<text x="{px(t):.1f}" y="{mt+ph+18}" font-size="11" fill="{MUTED}" text-anchor="middle">{t:.4g}</text>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1"/>')
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1"/>')
    if xlabel:
        out.append(f'<text x="{ml+pw/2:.0f}" y="{height-10}" font-size="11" fill="{MUTED}" text-anchor="middle">{_esc(xlabel)}</text>')
    if ylabel:
        out.append(f'<text transform="translate(16,{mt+ph/2:.0f}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">{_esc(ylabel)}</text>')
    for i, (label, xs, ys) in enumerate(series):
        c = PALETTE[i % len(PALETTE)]
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys) if y == y)
        if len(xs) <= 12:
            for x, y in zip(xs, ys):
                if y == y:
                    out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" fill="{c}"/>')
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.8" stroke-linejoin="round"/>')
        ly = 52 + i * 20
        out.append(f'<line x1="{ml+pw+16}" y1="{ly-4}" x2="{ml+pw+40}" y2="{ly-4}" stroke="{c}" stroke-width="2.4"/>')
        out.append(f'<text x="{ml+pw+46}" y="{ly}" font-size="11" fill="{TEXT}">{_esc(label)}</text>')
    out.append("</svg>")
    svg = "\n".join(out)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    _png_line(path, series, title, xlabel, ylabel, ylim)
    return path


def _mpl():
    """可选的 matplotlib 句柄；不可用则返回 None（SVG 路径不受影响）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except Exception:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 9
    return plt


def _png_path(svg_path: str) -> str:
    d = os.path.join(os.path.dirname(svg_path) or ".", "png")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, os.path.splitext(os.path.basename(svg_path))[0] + ".png")


def _png_line(path, series, title, xlabel, ylabel, ylim=None):
    plt = _mpl()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    for i, (label, xs, ys) in enumerate(series):
        ax.plot(list(xs), list(ys), color=PALETTE[i % len(PALETTE)], lw=1.6,
                marker="o" if len(xs) <= 12 else None, ms=3.5, label=str(label))
    if ylim:
        ax.set_ylim(*ylim)
    xs_all = sorted({float(x) for _, xs, _ in series for x in xs})
    if xs_all and len(xs_all) <= 15 and all(abs(v - round(v)) < 1e-9 for v in xs_all):
        ax.set_xticks(xs_all)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(_png_path(path), facecolor="white")
    plt.close(fig)


def bar_chart(path: str, labels: Sequence[str], values: Sequence[float], title: str = "",
              ylabel: str = "", width: int = 640, height: int = 340, fmt: str = "{:.3g}") -> str:
    ml, mr, mt, mb = 64, 24, 40, 56
    pw, ph = width - ml - mr, height - mt - mb
    vmax = max(values) if values else 1.0
    vmin = min(0.0, min(values) if values else 0.0)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
           f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>']
    if title:
        out.append(f'<text x="{ml}" y="24" font-size="14" font-weight="500" fill="{TEXT}">{_esc(title)}</text>')
    n = len(labels)
    bw = pw / max(1, n) * 0.62
    gap = pw / max(1, n)
    for i, (lab, v) in enumerate(zip(labels, values)):
        h = (v - vmin) / (vmax - vmin + 1e-12) * ph
        x = ml + gap * i + (gap - bw) / 2
        y = mt + ph - h
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{PALETTE[i % len(PALETTE)]}" opacity="0.85"/>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" font-size="11" fill="{TEXT}" text-anchor="middle">{fmt.format(v)}</text>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{mt+ph+18:.1f}" font-size="11" fill="{MUTED}" text-anchor="middle">{_esc(lab)}</text>')
    out.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1"/>')
    if ylabel:
        out.append(f'<text transform="translate(16,{mt+ph/2:.0f}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">{_esc(ylabel)}</text>')
    out.append("</svg>")
    svg = "\n".join(out)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    _png_bar(path, labels, values, title, ylabel, fmt)
    return path


def _png_bar(path, labels, values, title, ylabel, fmt):
    plt = _mpl()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    xs = range(len(labels))
    bars = ax.bar(xs, values, color=[PALETTE[i % len(PALETTE)] for i in xs], width=0.62, alpha=0.88)
    lo = min(0.0, min(values) if values else 0.0)
    hi = max(values) if values else 1.0
    span = hi - lo if hi > lo else 1.0
    ax.set_ylim(lo - span * 0.06, hi + span * 0.12)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + span * 0.02, fmt.format(v),
                ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([str(l) for l in labels], fontsize=8)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(_png_path(path), facecolor="white")
    plt.close(fig)


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
