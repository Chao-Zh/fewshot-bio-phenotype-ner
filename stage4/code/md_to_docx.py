# -*- coding: utf-8 -*-
"""把 report/exp4_report.md 转成排版好的 docx，供结题报告直接拼接。

只覆盖本报告实际用到的 Markdown 子集：标题 / 表格 / 有序无序列表 / 引用 / 图片 /
围栏代码 / 行内 **粗体** 与 `代码`。这样比引 pandoc 少一个外部依赖，且表格与中文字体
完全可控（报告里 57 行表格，pandoc 转出来通常是全黑框、没字号区分）。
"""
from __future__ import annotations

import argparse
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_CN, BODY_EN = "宋体", "Times New Roman"
HEAD_CN, HEAD_EN = "黑体", "Times New Roman"
MONO = "Consolas"
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x5A, 0x5A, 0x5A)
ACCENT = RGBColor(0x18, 0x5F, 0xA5)
HDR_FILL = "F2F5F9"
CODE_FILL = "F5F5F2"


# ---------------------------------------------------------------- 字体工具
def _set_run(run, cn=BODY_CN, en=BODY_EN, size=None, bold=None, color=None, italic=None):
    run.font.name = en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _shade(el, fill: str):
    """给 run / cell 上底色。"""
    tcPr = el.get_or_add_tcPr() if hasattr(el, "get_or_add_tcPr") else el
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _para_border(p, edge="bottom", sz=6, color="C9C7C0"):
    pPr = p._p.get_or_add_pPr()
    bdr = pPr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr")
        pPr.append(bdr)
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:space"), "4")
    e.set(qn("w:color"), color)
    bdr.append(e)


# ---------------------------------------------------------------- 行内解析
_INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*\*)")


def add_inline(p, text: str, size=10.5, cn=BODY_CN, color=INK, bold=False):
    for chunk in _INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            r = p.add_run(chunk[2:-2])
            _set_run(r, cn=cn, size=size, bold=True, color=color)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            r = p.add_run(chunk[1:-1])
            _set_run(r, cn=MONO, en=MONO, size=size - 1.0, color=RGBColor(0x8A, 0x2B, 0x2B))
            _shade(r._element.get_or_add_rPr(), CODE_FILL)
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            r = p.add_run(chunk[1:-1])
            _set_run(r, cn=cn, size=size, bold=bold, color=color, italic=True)
        else:
            r = p.add_run(chunk)
            _set_run(r, cn=cn, size=size, bold=bold, color=color)


# ---------------------------------------------------------------- 文档骨架
def new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.4)

    st = doc.styles["Normal"]
    st.font.name = BODY_EN
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.4
    pf.space_after = Pt(4)
    return doc


def add_heading(doc, text, level):
    # 用内置标题样式，Word 导航窗格/自动目录才认得出层级；字体再逐 run 覆盖
    p = doc.add_paragraph(style=f"Heading {level}")
    pf = p.paragraph_format
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before, pf.space_after = Pt(0), Pt(14)
        size = 18
    elif level == 2:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before, pf.space_after = Pt(14), Pt(6)
        size = 13.5
        _para_border(p, "bottom", 4, "D8D6CF")
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.space_before, pf.space_after = Pt(10), Pt(4)
        size = 11.5
    pf.keep_with_next = True
    pf.first_line_indent = Cm(0)
    add_inline(p, text, size=size, cn=HEAD_CN, color=INK, bold=True)
    for r in p.runs:
        r.font.color.rgb = ACCENT if level == 1 else INK
    return p


def add_bullet(doc, text, level=0, ordered=False, marker=""):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.75 + 0.6 * level)
    pf.first_line_indent = Cm(-0.45)
    pf.space_after = Pt(2.5)
    head = marker if ordered else ("·" if level else "—")
    r = p.add_run(f"{head} ")
    _set_run(r, size=10.5, color=MUTED)
    add_inline(p, text)
    return p


def add_quote(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.6)
    pf.space_before, pf.space_after = Pt(3), Pt(6)
    _para_border(p, "left", 12, "C9C7C0")
    add_inline(p, text, size=9.5, color=MUTED)
    return p


def add_code_block(doc, lines):
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.5)
        pf.space_after = Pt(1 if i < len(lines) - 1 else 6)
        pf.line_spacing = 1.1
        r = p.add_run(line if line else " ")
        _set_run(r, cn=MONO, en=MONO, size=9, color=RGBColor(0x33, 0x33, 0x33))
        _shade(p._p.get_or_add_pPr(), CODE_FILL)


def add_image(doc, path: str, caption: str):
    real = path
    if path.lower().endswith(".svg"):
        cand = os.path.join(os.path.dirname(path), "png",
                            os.path.splitext(os.path.basename(path))[0] + ".png")
        if os.path.exists(cand):
            real = cand
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    if os.path.exists(real) and not real.lower().endswith(".svg"):
        p.add_run().add_picture(real, width=Cm(15.4))
    else:
        add_inline(p, f"[图见 {os.path.basename(path)}]", size=9.5, color=MUTED)
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(10)
        add_inline(c, caption, size=9, color=MUTED)


def _disp_len(s: str) -> int:
    """显示宽度：CJK 按 2 个西文字符算，否则列宽分配会严重失衡。"""
    return sum(2 if ord(c) > 127 else 1 for c in str(s))


def _is_numeric(s: str) -> bool:
    t = str(s).strip().replace(",", "").replace("±", "").replace("%", "")
    for ch in "+-.0123456789 ":
        t = t.replace(ch, "")
    return t == "" and any(c.isdigit() for c in str(s))


def _table_borders(t, color="D5D3CC", sz=4):
    tblPr = t._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        b.append(e)
    tblPr.append(b)


def _col_widths(rows, ncol, avail_cm=15.8):
    """按内容显示宽度的中位数分配列宽，长文本列拿更多空间。

    列宽下限按表头自身宽度算（9pt 下一个 CJK 字符约 0.19cm + 单元格内边距），
    否则「F1 均值」这类短表头会被挤成两行。
    """
    w = []
    for j in range(ncol):
        body = sorted(_disp_len(r[j]) for r in rows[1:]) or [4]
        # 小表（≤8 行）直接按最长单元格给宽度，保证任何一格都不折行；
        # 大表取 80 分位，避免一条 78 字的说明把整列吃掉
        q80 = body[min(len(body) - 1, int(round(0.8 * (len(body) - 1))))]
        base = max(body) if len(body) <= 8 else q80
        head = _disp_len(rows[0][j])
        # 表头可以折行（论文里很常见），权重压到 0.75 且不封顶 10，否则长表头会抢走
        # 数据列的宽度、把「C Muon+Ridge」这种数据挤成两行
        w.append(max(base, min(head, 10) * 0.75, 3.0))
    floors = [min(2.8, max(1.35, 0.185 * min(_disp_len(rows[0][j]), 11) + 0.42))
              for j in range(ncol)]
    total = sum(w)
    cw = [avail_cm * x / total for x in w]
    for _ in range(4):
        short = [k for k, x in enumerate(cw) if x < floors[k]]
        if not short:
            break
        rest = avail_cm - sum(floors[k] for k in short)
        pool = [(k, x) for k, x in enumerate(cw) if k not in short]
        s = sum(x for _, x in pool) or 1.0
        new = list(cw)
        for k in short:
            new[k] = floors[k]
        for k, x in pool:
            new[k] = rest * x / s
        if max(new) < 0.8:      # 兜底：比例失衡时退回均分
            return [avail_cm / ncol] * ncol
        cw = new

    # 兜底：短标签/数字列必须放得下一行（否则出现「B / NS=bf16」这种断行）；
    # 长文本列（备注类）本来就该折行，只给 2cm 下限，让它当 donor
    need = []
    for j in range(ncol):
        mx = max(_disp_len(r[j]) for r in rows)
        # 只有真正的长句（>26 显示宽）才允许当 donor 折行；14 太松，会把
        # 「T7 真实复合反传」这类标签列也判成正文列，压到 2cm 后折成三行
        need.append(0.185 * mx + 0.48 if mx <= 26 else 2.0)
    for _ in range(4):
        short = [k for k in range(ncol) if cw[k] < need[k] - 0.02]
        if not short:
            break
        for k in short:
            donor = max(range(ncol), key=lambda x: cw[x] - need[x])
            deficit = need[k] - cw[k]
            if donor == k or cw[donor] - deficit < need[donor]:
                continue
            cw[donor] -= deficit
            cw[k] = need[k]
    return cw


def add_table(doc, rows, header=True):
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    size = 8.5 if ncol >= 7 else (9.0 if ncol >= 5 else 9.5)
    cw = _col_widths(rows, ncol)
    num_col = [False] * ncol
    for j in range(1, ncol):
        vals = [r[j] for r in rows[1:] if str(r[j]).strip()]
        num_col[j] = bool(vals) and sum(_is_numeric(v) for v in vals) >= 0.7 * len(vals)

    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    _table_borders(t)
    for j, wcm in enumerate(cw):
        t.columns[j].width = Cm(wcm)

    for i, row in enumerate(rows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trPr.append(cs)
        for j, cell_text in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(cw[j])
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.first_line_indent = Cm(0)
            if i < len(rows) - 1:      # 整表尽量不跨页（除最后一行都「与下段同页」）
                p.paragraph_format.keep_with_next = True
            if i == 0 and header:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(p, cell_text, size=size, cn=HEAD_CN, bold=True)
                _shade(cell._tc.get_or_add_tcPr(), HDR_FILL)
            else:
                if num_col[j]:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(p, cell_text, size=size)
    if header and len(t.rows):
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(2)
    gap.paragraph_format.line_spacing = 0.6
    return t


# ---------------------------------------------------------------- 主流程
def _split_row(line: str):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def convert(md_path: str, out_path: str, title_suffix: str = ""):
    with open(md_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    doc = new_doc()
    i, n = 0, len(lines)
    n_tab = n_img = 0
    while i < n:
        line = lines[i]
        s = line.strip()

        if not s:
            i += 1
            continue

        # 围栏代码
        if s.startswith("```"):
            buf = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            add_code_block(doc, buf)
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            lvl = len(m.group(1))
            add_heading(doc, m.group(2).strip(), min(lvl, 3))
            i += 1
            continue

        # 水平线
        if re.fullmatch(r"(-{3,}|\*{3,})", s):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
            _para_border(p, "bottom", 4, "E3E1DA")
            i += 1
            continue

        # 图片
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
        if m:
            add_image(doc, os.path.join(os.path.dirname(md_path), m.group(2)), m.group(1))
            n_img += 1
            i += 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|?$", lines[i + 1].strip()):
            rows = [_split_row(s)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            n_tab += 1
            continue

        # 引用
        if s.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            add_quote(doc, " ".join(x for x in buf if x))
            continue

        # 列表
        m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if m:
            level = len(m.group(1)) // 2
            ordered = bool(re.match(r"\d", m.group(2)))
            marker = m.group(2) if ordered else ""
            add_bullet(doc, m.group(3).strip(), level=min(level, 2), ordered=ordered,
                       marker=marker if ordered else "")
            i += 1
            continue

        # 普通段落
        buf = [s]
        i += 1
        while i < n:
            nxt = lines[i]
            ns = nxt.strip()
            if (not ns or ns.startswith(("#", "|", ">", "```", "!["))
                    or re.match(r"^(\s*)([-*+]|\d+[.)])\s+", nxt)
                    or re.fullmatch(r"(-{3,}|\*{3,})", ns)):
                break
            buf.append(ns)
            i += 1
        p = doc.add_paragraph()
        add_inline(p, " ".join(buf))

    # 页脚页码
    for sec in doc.sections:
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        _set_run(r, size=9, color=MUTED)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        r._element.addnext(fld)

    if title_suffix:
        doc.core_properties.title = title_suffix
    doc.core_properties.author = "实训实验四"
    doc.save(out_path)
    return n_tab, n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    md = a.md or os.path.join(here, "report", "exp4_report.md")
    out = a.out or os.path.join(here, "report", "实验四_Muon适配_报告.docx")
    nt, ni = convert(md, out, title_suffix="实验四：AdamW → Muon 优化器替换")
    print(f"[docx] {os.path.basename(out)}  表格 {nt} 张，图 {ni} 幅，"
          f"{os.path.getsize(out)/1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
