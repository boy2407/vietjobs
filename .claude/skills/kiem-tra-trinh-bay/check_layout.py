"""Measure the layout of the thesis Google Doc: margins, fonts, spacing, headings vs
MỤC LỤC, captions, stale list-of-figures/tables, page breaks around tables, figures
and headings, image resolution, stray fonts, and Latin-script terms.

Stdlib + poppler only (pdftotext, pdfimages, pdffonts), so it runs with /usr/bin/python3.
Usage: python3 check_layout.py [--out DIR] [--doc-json F --pdf F]
Without --doc-json/--pdf it fetches both with `gws` into DIR.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

DOC_ID = "18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw"
CM = 72 / 2.54
# docs/bao-cao/00-index.md §4 — the university template.
SPEC_MARGIN = {"marginLeft": 3.5 * CM, "marginRight": 2.0 * CM,
               "marginTop": 3.0 * CM, "marginBottom": 3.5 * CM}
SPEC_FONT, SPEC_SIZE, SPEC_SPACING, SPEC_INDENT = "Times New Roman", 13, 150, 1.27 * CM
H1_SIZES = (14, 15, 16)
MIN_PPI, OK_PPI = 150, 200
CAPTION = re.compile(r"^(Hình|Bảng)\s+(\d+)\.(\d+)\s*([:.]?)")
MANUAL_NUM = re.compile(r"^\s*(Chương\s+)?\d+(\.\d+)*\.?\s")
VN_SYLLABLE = re.compile(r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
                         r"[aeiouy]{1,3}(ng|nh|ch|[cmnpt])?$")


def norm(s: str) -> str:
    s = re.sub(r"[​-‍﻿]", "", unicodedata.normalize("NFC", s))  # Docs puts U+200B after list numbers
    return re.sub(r"\s+", " ", s).strip()


def pt(dim) -> float | None:
    return dim.get("magnitude", 0.0) if dim else None


# ---------------------------------------------------------------- Doc JSON model
class Doc:
    def __init__(self, d: dict):
        self.d = d
        self.styles = {s["namedStyleType"]: s for s in d["namedStyles"]["styles"]}
        self.items = d["body"]["content"]

    def text(self, p: dict) -> str:
        return "".join(e.get("textRun", {}).get("content", "") for e in p["elements"])

    def has_image(self, p: dict) -> bool:
        return any("inlineObjectElement" in e for e in p["elements"])

    def pstyle(self, p: dict, key: str):
        own = p["paragraphStyle"].get(key)
        if own is not None:
            return own
        named = self.styles.get(p["paragraphStyle"].get("namedStyleType", "NORMAL_TEXT"), {})
        return named.get("paragraphStyle", {}).get(key,
               self.styles["NORMAL_TEXT"]["paragraphStyle"].get(key))

    def tstyle(self, p: dict, run: dict, key: str):
        own = run.get("textStyle", {}).get(key)
        if own is not None:
            return own
        named = self.styles.get(p["paragraphStyle"].get("namedStyleType", "NORMAL_TEXT"), {})
        return named.get("textStyle", {}).get(key,
               self.styles["NORMAL_TEXT"].get("textStyle", {}).get(key))

    def runs(self, p: dict):
        for e in p["elements"]:
            if "textRun" in e and e["textRun"]["content"].strip():
                yield e["textRun"]


def kind(el: dict) -> str:
    return next(k for k in el if k not in ("startIndex", "endIndex"))


def cell_text(doc: Doc, cell: dict) -> str:
    return norm(" ".join(doc.text(c["paragraph"]) for c in cell["content"] if "paragraph" in c))


# ---------------------------------------------------------------- checks on the Doc
def check_margins(doc: Doc, out: list):
    sections, cur, start = [], doc.d["documentStyle"], 0
    for el in doc.items:
        if kind(el) == "sectionBreak" and el["sectionBreak"].get("sectionStyle"):
            sections.append((start, cur))
            cur, start = {**cur, **el["sectionBreak"]["sectionStyle"]}, el.get("startIndex", 0)
    sections.append((start, cur))
    first_h1 = next(el.get("startIndex", 0) for el in doc.items if kind(el) == "paragraph"
                    and el["paragraph"]["paragraphStyle"].get("namedStyleType") == "HEADING_1")
    for i, (s, st) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else 10 ** 9
        if end <= first_h1:
            continue  # cover, thanks, lists: the template only fixes the body margins
        bad = {k: round(pt(st.get(k)) / CM, 2) for k, v in SPEC_MARGIN.items()
               if st.get(k) and abs(pt(st[k]) - v) > 1.5}
        if bad:
            out.append(f"Section từ index {s}: lề (cm) {bad} — chuẩn trái 3,5 / phải 2,0 / trên 3,0 / dưới 3,5")


def check_text_style(doc: Doc, out: list):
    fonts, align, spacing, indent = (collections.defaultdict(list) for _ in range(4))
    started = False
    for el in doc.items:
        if kind(el) == "table" and started:
            for row in el["table"]["tableRows"]:
                for cell in row["tableCells"]:
                    for c in cell["content"]:
                        if "paragraph" in c:
                            for r in doc.runs(c["paragraph"]):
                                f = (doc.tstyle(c["paragraph"], r, "weightedFontFamily") or {}).get("fontFamily")
                                if f and f != SPEC_FONT:
                                    fonts[("bảng", f, None)].append((el.get("startIndex", 0), r["content"]))
            continue
        if kind(el) != "paragraph":
            continue
        p = el["paragraph"]
        st = p["paragraphStyle"].get("namedStyleType", "NORMAL_TEXT")
        started = started or st == "HEADING_1"
        t = norm(doc.text(p))
        if not started or not t:
            continue
        idx = el.get("startIndex", 0)
        for r in doc.runs(p):
            f = (doc.tstyle(p, r, "weightedFontFamily") or {}).get("fontFamily")
            size = pt(doc.tstyle(p, r, "fontSize"))
            want = H1_SIZES if st == "HEADING_1" else (SPEC_SIZE,)
            if f != SPEC_FONT or (st in ("NORMAL_TEXT", "HEADING_1") and size not in want):
                fonts[(st, f, size)].append((idx, r["content"]))
        if st.startswith("HEADING"):
            if not all(doc.tstyle(p, r, "bold") for r in doc.runs(p)):
                fonts[(st, "không đậm", None)].append((idx, t))
            continue
        if st != "NORMAL_TEXT" or CAPTION.match(t) or "bullet" in p:
            continue
        a = doc.pstyle(p, "alignment")
        if a not in ("JUSTIFIED",):
            align[a].append((idx, t))
        ls = doc.pstyle(p, "lineSpacing")
        if ls and abs(ls - SPEC_SPACING) > 1:
            spacing[ls].append((idx, t))
        ind = pt(doc.pstyle(p, "indentFirstLine"))
        if ind is None or abs(ind - SPEC_INDENT) > 2:
            indent[round((ind or 0) / CM, 2)].append((idx, t))

    def dump(title, groups, fmt):
        for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            ex = "; ".join(f"[{i}] {s.strip()[:40]!r}" for i, s in v[:3])
            out.append(f"{title} {fmt(k)}: {len(v)} chỗ — vd {ex}")
    dump("Font/cỡ", fonts, lambda k: f"{k[0]} font={k[1]} cỡ={k[2]}")
    dump("Căn lề đoạn", align, lambda k: f"{k} (chuẩn JUSTIFIED)")
    dump("Giãn dòng", spacing, lambda k: f"{k}% (chuẩn 150%)")
    dump("Thụt đầu dòng", indent, lambda k: f"{k} cm (chuẩn 1,27 cm)")


def headings(doc: Doc) -> list[dict]:
    hs, ch, sec, sub = [], 0, 0, 0
    for el in doc.items:
        if kind(el) != "paragraph":
            continue
        p = el["paragraph"]
        st = p["paragraphStyle"].get("namedStyleType", "")
        if not st.startswith("HEADING") or st > "HEADING_3":
            continue
        t, listed = norm(doc.text(p)), "bullet" in p
        typed = re.match(r"^(?:Chương\s+)?(\d+)(?:\.(\d+))?(?:\.(\d+))?\.?\s", t)
        if typed and not listed:  # a hand-typed number still moves the counters
            ch, sec, sub = (int(g) if g else 0 for g in typed.groups())
            hs.append({"idx": el.get("startIndex", 0), "style": st, "text": t, "listed": False,
                       "label": t, "chapter": ch})
            continue
        if st == "HEADING_1":
            ch, sec, sub = (ch + 1 if listed else ch), 0, 0
            num = f"Chương {ch}." if listed else ""
        elif st == "HEADING_2":
            sec, sub = sec + 1, 0
            num = f"{ch}.{sec}." if listed else ""
        else:
            sub += 1
            num = f"{ch}.{sec}.{sub}." if listed else ""
        hs.append({"idx": el.get("startIndex", 0), "style": st, "text": t, "listed": listed,
                   "label": norm(f"{num} {t}"), "chapter": ch})
    return hs


def check_headings(doc: Doc, hs: list[dict], out: list):
    content = [el for el in doc.items if kind(el) == "table" or (kind(el) == "paragraph"
               and (norm(doc.text(el["paragraph"])) or doc.has_image(el["paragraph"])))]
    for a, b in zip(content, content[1:]):
        sa = a.get("paragraph", {}).get("paragraphStyle", {}).get("namedStyleType", "")
        sb = b.get("paragraph", {}).get("paragraphStyle", {}).get("namedStyleType", "")
        if sa.startswith("HEADING") and sb.startswith("HEADING") and sb <= sa:
            out.append(f"Đề mục [{a.get('startIndex', 0)}] {norm(doc.text(a['paragraph']))[:50]!r} không có nội dung")
    typed = [h for h in hs if MANUAL_NUM.match(h["text"])]
    double = [h for h in typed if h["listed"]]
    for h in double:
        out.append(f"Đề mục [{h['idx']}] {h['text'][:50]!r} gõ số tay mà vẫn trong list tự đánh số → hiện hai lần số")
    single = [MANUAL_NUM.match(h["text"]).group(0).strip() for h in typed if not h["listed"]]
    if single:
        out.append(f"{len(single)}/{len(hs)} đề mục gõ số tay thay vì dùng list tự đánh số (dễ lệch số khi thêm/bớt mục, "
                   f"thụt lề khác các mục tự đánh số): {', '.join(single[:50])}")
    toc, inside = [], False
    for el in doc.items:
        if kind(el) != "paragraph":
            continue
        p = el["paragraph"]
        t = norm(doc.text(p))
        if p["paragraphStyle"].get("namedStyleType") == "TITLE":
            inside = t == "MỤC LỤC"
            continue
        if inside and t:
            toc.append(re.sub(r"\s*\.{2,}.*$|\t\d+$", "", t))
    if not toc:
        out.append("Không thấy MỤC LỤC (đoạn TITLE 'MỤC LỤC').")
        return
    key = lambda s: re.sub(r"[\s:.\-–]+", " ", s).strip().lower()
    body = [h["label"] for h in hs] + [norm(doc.text(el["paragraph"])) for el in doc.items
            if kind(el) == "paragraph" and el["paragraph"]["paragraphStyle"].get("namedStyleType") == "TITLE"]
    bk, tk = {key(b) for b in body}, {key(t) for t in toc}
    for t in toc:
        if key(t) not in bk:
            out.append(f"MỤC LỤC có {t!r} nhưng thân bài không có đề mục khớp")
    for h in hs:
        if key(h["label"]) not in tk:
            out.append(f"Đề mục thân bài {h['label']!r} không khớp dòng nào trong MỤC LỤC")


def captions(doc: Doc, hs: list[dict]) -> list[dict]:
    """Captions in body order, with what sits right before/after them."""
    chapter_at = lambda idx: max([h["chapter"] for h in hs if h["idx"] <= idx] or [0])
    caps, seq = [], [el for el in doc.items if not (kind(el) == "paragraph"
                    and not norm(doc.text(el["paragraph"])) and not doc.has_image(el["paragraph"]))]
    for i, el in enumerate(seq):
        if kind(el) != "paragraph" or el.get("startIndex", 0) < (hs[0]["idx"] if hs else 0):
            continue
        t = norm(doc.text(el["paragraph"]))
        m = CAPTION.match(t)
        centered = doc.pstyle(el["paragraph"], "alignment") == "CENTER"
        if not m or (not m.group(4) and not centered):
            continue  # a body sentence that starts "Hình 3.1 cho …"
        prev = seq[i - 1] if i else None
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        caps.append({"idx": el.get("startIndex", 0), "kind": m.group(1), "chap": int(m.group(2)),
                     "n": int(m.group(3)), "sep": m.group(4), "text": t,
                     "chapter_here": chapter_at(el.get("startIndex", 0)),
                     "prev_image": prev.get("startIndex", 0) if prev and kind(prev) == "paragraph"
                                   and doc.has_image(prev["paragraph"]) else None,
                     "next_table": nxt if nxt and kind(nxt) == "table" else None})
    return caps


def check_captions(doc: Doc, caps: list[dict], hs: list[dict], out: list):
    seen = collections.Counter()
    last = collections.defaultdict(int)
    for c in caps:
        tag = f"{c['kind']} {c['chap']}.{c['n']} [{c['idx']}]"
        if c["sep"] != ":":
            out.append(f"{tag}: thiếu dấu hai chấm sau số — chuẩn '{c['kind']} n.m: …'")
        if c["chapter_here"] and c["chap"] != c["chapter_here"]:
            out.append(f"{tag}: nằm trong Chương {c['chapter_here']} nhưng mang số chương {c['chap']}")
        k = (c["kind"], c["chap"])
        seen[(c["kind"], c["chap"], c["n"])] += 1
        if seen[(c["kind"], c["chap"], c["n"])] > 1:
            out.append(f"{tag}: trùng số với một {c['kind'].lower()} khác")
        elif c["n"] != last[k] + 1:
            out.append(f"{tag}: số nhảy từ {c['chap']}.{last[k]} sang {c['chap']}.{c['n']}")
        last[k] = max(last[k], c["n"])
        if c["kind"] == "Bảng" and not c["next_table"]:
            out.append(f"{tag}: không có bảng ngay sau chú thích (chuẩn: chú thích bảng đặt TRÊN bảng)")
        if c["kind"] == "Hình" and c["prev_image"] is None:
            out.append(f"{tag}: không có ảnh ngay trước chú thích (chuẩn: chú thích hình đặt DƯỚI hình)")
    start = hs[0]["idx"] if hs else 0
    cap_tables = {id(c["next_table"]) for c in caps if c["next_table"]}
    for el in doc.items:
        if kind(el) == "table" and el.get("startIndex", 0) > start and id(el) not in cap_tables:
            out.append(f"Bảng [{el['startIndex']}] ({el['table']['rows']}×{el['table']['columns']}, ô đầu "
                       f"{cell_text(doc, el['table']['tableRows'][0]['tableCells'][0])[:30]!r}) không có chú thích ngay trên")
    captioned = {c["prev_image"] for c in caps if c["prev_image"]}
    bare = [str(i) for i in image_paragraphs(doc) if i > start and i not in captioned]
    if bare:
        out.append(f"{len(bare)} ảnh không có chú thích 'Hình n.m:' ngay dưới, index [{', '.join(bare)}] — "
                   "nếu là ảnh công thức thì bỏ qua, nếu là hình thì cần chú thích")


def image_paragraphs(doc: Doc) -> list[int]:
    return [el.get("startIndex", 0) for el in doc.items
            if kind(el) == "paragraph" and doc.has_image(el["paragraph"])]


def check_lists(doc: Doc, caps: list[dict], out: list):
    """DANH MỤC HÌNH / BẢNG are auto tables of contents; flag entries that no longer
    match a caption (the author refreshes them by hand in the Docs UI)."""
    body = {"Hình": {c["text"] for c in caps if c["kind"] == "Hình"},
            "Bảng": {c["text"] for c in caps if c["kind"] == "Bảng"}}
    for el in doc.items:
        if kind(el) != "tableOfContents":
            continue
        entries = [re.sub(r"\t?\d+$", "", norm(doc.text(p["paragraph"]))).strip()
                   for p in el["tableOfContents"]["content"] if "paragraph" in p]
        entries = [e for e in entries if e]
        k = "Hình" if entries and entries[0].startswith("Hình") else "Bảng"
        missing = sorted(body[k] - set(entries))
        extra = [e for e in entries if e not in body[k]]
        if missing or extra:
            out.append(f"DANH MỤC {k.upper()} [{el['startIndex']}] đã cũ — cần bấm cập nhật: "
                       f"{len(extra)} dòng không còn khớp chú thích, thiếu {len(missing)} chú thích. "
                       f"Vd thừa: {extra[:2]}; vd thiếu: {missing[:2]}")


# ---------------------------------------------------------------- PDF model
class Pdf:
    def __init__(self, path: Path):
        xml = subprocess.run(["pdftotext", "-bbox-layout", str(path), "-"],
                             capture_output=True, text=True, check=True).stdout
        xml = re.sub(r'\sxmlns="[^"]+"', "", xml, count=1)
        root = ET.fromstring(xml)
        self.pages = []  # list of (height, [(text, yMin, yMax)])
        for pg in root.iter("page"):
            lines = [(norm(" ".join(w.text or "" for w in ln.iter("word"))),
                      float(ln.get("yMin")), float(ln.get("yMax"))) for ln in pg.iter("line")]
            self.pages.append((float(pg.get("height")), lines))
        self.path = path

    def label(self, p: int) -> str:
        """Physical PDF page, plus the number printed in the footer when there is one."""
        h, lines = self.pages[p]
        printed = [t for t, y0, _ in lines if y0 > h - SPEC_MARGIN["marginBottom"] and re.fullmatch(r"[0-9ivxlc]+", t)]
        return f"{p + 1} (số in {printed[-1]})" if printed else str(p + 1)

    def find(self, needle: str, cur: tuple[int, int], mode: str = "in", span: int | None = None):
        n = norm(MANUAL_NUM.sub("", needle) if mode == "in" else needle)
        if mode == "in":  # one PDF line may hold only the start of a wrapped heading or cell
            n = n[:40] if len(n) <= 40 else n[:40].rsplit(" ", 1)[0]
        if len(n) < 3:
            return None
        p0, l0 = cur
        last = len(self.pages) if span is None else min(len(self.pages), p0 + span + 1)
        for p in range(p0, last):
            lines = self.pages[p][1]
            for li in range(l0 if p == p0 else 0, len(lines)):
                t = lines[li][0]
                if (mode == "eq" and t == n) or (mode == "in" and n in t):
                    return p, li
        return None

    def body_lines_below(self, p: int, li: int, bottom: float) -> int:
        h, lines = self.pages[p]
        return sum(1 for t, y0, _ in lines[li + 1:] if y0 < h - bottom - 2 and not t.isdigit())


def check_pdf(doc: Doc, pdf: Pdf, hs: list[dict], caps: list[dict], out: list):
    bottom = SPEC_MARGIN["marginBottom"]
    cur = (0, 0)
    # walk the front-matter titles first so later matches cannot land in MỤC LỤC / DANH MỤC
    for el in doc.items:
        if kind(el) == "paragraph" and el["paragraph"]["paragraphStyle"].get("namedStyleType") == "TITLE" \
                and (not hs or el.get("startIndex", 0) < hs[0]["idx"]):
            hit = pdf.find(doc.text(el["paragraph"]), cur, "eq")
            cur = (hit[0], hit[1] + 1) if hit else cur
    cur = (cur[0] + 1, 0)
    cap_by_idx = {c["idx"]: c for c in caps}
    head_by_idx = {h["idx"]: h for h in hs}
    lost = []
    for el in doc.items:
        idx = el.get("startIndex", 0)
        if idx in head_by_idx:
            h = head_by_idx[idx]
            hit = pdf.find(h["text"], cur)
            if not hit:
                lost.append(f"đề mục {h['label'][:40]!r}")
                continue
            cur = (hit[0], hit[1] + 1)
            if pdf.body_lines_below(*hit, bottom) <= 1:
                out.append(f"Trang {pdf.label(hit[0])}: đề mục {h['label'][:50]!r} nằm cuối trang, nội dung sang trang sau")
        elif idx in cap_by_idx:
            c = cap_by_idx[idx]
            hit = pdf.find(c["text"], cur)
            if not hit:
                lost.append(f"chú thích {c['kind']} {c['chap']}.{c['n']}")
                continue
            c["page"] = hit[0]
            cur = (hit[0], hit[1] + 1)
            t = c["next_table"]
            if not t:
                continue
            rows = t["table"]["tableRows"]
            pages = []
            for r in rows:
                # a cell can wrap, so search the first word or two of every cell and keep the
                # earliest hit; one long cell searched alone can match a later table instead
                hits = []
                for x in r["tableCells"]:
                    words = cell_text(doc, x).split()
                    needle = " ".join(words[:2]) if len(" ".join(words[:2])) <= 14 else (words[0] if words else "")
                    h = pdf.find(needle, cur, span=1) if needle else None
                    if h:
                        hits.append(h)
                hit = min(hits) if hits else None
                pages.append(hit[0] if hit else None)
                if hit:
                    cur = (hit[0], hit[1] + 1)
            tag = f"Bảng {c['chap']}.{c['n']}"
            known = [p for p in pages if p is not None]
            if not known:
                lost.append(tag)
                continue
            if known[0] != c["page"]:
                out.append(f"Trang {pdf.label(c['page'])}: chú thích {tag} ở cuối trang, bảng bắt đầu trang {pdf.label(known[0])}")
            if len(pages) > 1 and pages[0] is not None and pages[1] is not None and pages[0] != pages[1]:
                out.append(f"Trang {pdf.label(pages[0])}: dòng đầu (tiêu đề cột) của {tag} nằm một mình, "
                           f"phần thân bắt đầu trang {pdf.label(pages[1])}")
            if known[-1] != known[0]:
                hdr = rows[0].get("tableRowStyle", {}).get("tableHeader")
                out.append(f"Trang {pdf.label(known[0])}–{pdf.label(known[-1])}: {tag} trải {known[-1] - known[0] + 1} trang"
                           + ("" if hdr else " và KHÔNG lặp dòng tiêu đề ở trang sau (Docs: Thuộc tính bảng → Ghim hàng tiêu đề)"))
    if lost:
        out.append(f"Không định vị được trên PDF (kiểm tra bằng mắt): {', '.join(lost[:15])}")

    imgs = subprocess.run(["pdfimages", "-list", str(pdf.path)], capture_output=True, text=True,
                          check=True).stdout.splitlines()[2:]
    paras = image_paragraphs(doc)
    cap_of = {c["prev_image"]: c for c in caps if c["prev_image"]}
    if len(paras) != len(imgs):
        out.append(f"Docs có {len(paras)} ảnh, PDF có {len(imgs)} — không ghép được ảnh với chú thích, chỉ báo ppi")
    for i, line in enumerate(imgs):
        f = line.split()
        page, w, hgt, xppi = int(f[0]), int(f[3]), int(f[4]), float(f[12])
        cap = cap_of.get(paras[i]) if len(paras) == len(imgs) else None
        tag = f"Hình {cap['chap']}.{cap['n']}" if cap else f"ảnh thứ {i + 1}"
        if xppi < MIN_PPI:
            out.append(f"Trang {pdf.label(page - 1)}: {tag} chỉ {xppi:.0f} ppi ({w}×{hgt} px) — mờ khi in, cần xuất lại ≥ {OK_PPI} ppi")
        elif xppi < OK_PPI:
            out.append(f"Trang {pdf.label(page - 1)}: {tag} {xppi:.0f} ppi — tạm được, nên ≥ {OK_PPI} ppi")
        if cap and cap.get("page") is not None and cap["page"] + 1 != page:
            out.append(f"Trang {pdf.label(page - 1)}: {tag} ở trang này, chú thích sang trang {pdf.label(cap['page'])}")


def check_fonts(pdf: Pdf, out: list):
    stray = collections.defaultdict(list)
    for p in range(1, len(pdf.pages) + 1):
        res = subprocess.run(["pdffonts", "-f", str(p), "-l", str(p), str(pdf.path)],
                             capture_output=True, text=True).stdout.splitlines()[2:]
        for line in res:
            name = line.split()[0].split("+")[-1]
            if not name.startswith("TimesNewRoman"):
                stray[name].append(p)
    for name, pages in stray.items():
        note = " (emoji/icon trong văn bản)" if "Emoji" in name else ""
        out.append(f"Font lạ {name}{note} ở trang {pages[:12]}{' …' if len(pages) > 12 else ''}")


# ---------------------------------------------------------------- terms
def check_terms(doc: Doc, hs: list[dict], out: list):
    """Latin-script tokens that are not Vietnamese syllables: English words, names,
    acronyms. Grouped case-insensitively so spelling variants show side by side."""
    started, refs = False, False
    first, variants, count = {}, collections.defaultdict(collections.Counter), collections.Counter()
    def flat(items):  # body paragraphs and the paragraphs inside table cells, in order
        for el in items:
            if kind(el) == "paragraph":
                yield el
            elif kind(el) == "table":
                for row in el["table"]["tableRows"]:
                    for cell in row["tableCells"]:
                        yield from flat(cell["content"])
    for el in flat(doc.items):
        p = el["paragraph"]
        t = norm(doc.text(p))
        st = p["paragraphStyle"].get("namedStyleType", "")
        started = started or st == "HEADING_1"
        if st in ("TITLE", "HEADING_1") and not p.get("bullet"):
            refs = "TÀI LIỆU THAM KHẢO" in t.upper()
        if not started or refs:
            continue
        for r in doc.runs(p):
            italic = bool(doc.tstyle(p, r, "italic"))
            for tok in re.findall(r"[^\W_][\w\-]*", r["content"]):
                tok = tok.strip("-")
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]+", tok) or tok.isdigit():
                    continue
                low = tok.lower()
                if VN_SYLLABLE.match(low) and tok[1:] == tok[1:].lower():
                    continue
                variants[low][tok] += 1
                count[low] += 1
                first.setdefault(low, (el.get("startIndex", 0), italic, t[:60]))
    rows = sorted(count, key=lambda k: (-(len(variants[k]) > 1), -count[k]))
    out.append(f"{len(rows)} từ Latin-script khác nhau (ngoài tài liệu tham khảo). "
               "Cột: từ — các cách viết (số lần) — lần đầu [index] (nghiêng?) — ngữ cảnh")
    for k in rows[:120]:
        v = ", ".join(f"{w}({n})" for w, n in variants[k].most_common())
        i, it, ctx = first[k]
        mark = "⚠ nhiều cách viết — " if len(variants[k]) > 1 else ""
        out.append(f"{mark}{v} — [{i}] {'nghiêng' if it else 'thẳng'} — {ctx!r}")


# ---------------------------------------------------------------- main
def fetch(out: Path) -> tuple[Path, Path]:
    j, p = out / "doc.json", out / "bao-cao.pdf"
    with open(j, "w") as f:
        subprocess.run(["gws", "docs", "documents", "get", "--params",
                        json.dumps({"documentId": DOC_ID})], stdout=f, check=True)
    subprocess.run(["gws", "drive", "files", "export", "--params",
                    json.dumps({"fileId": DOC_ID, "mimeType": "application/pdf"}), "-o", p.name],
                   check=True, capture_output=True, cwd=out)  # gws refuses -o outside the cwd
    return j, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--doc-json", type=Path)
    ap.add_argument("--pdf", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jpath, ppath = (a.doc_json, a.pdf) if a.doc_json and a.pdf else fetch(a.out)
    doc, pdf = Doc(json.loads(jpath.read_text())), Pdf(ppath)
    hs = headings(doc)
    caps = captions(doc, hs)
    sections = {}
    for title, fn in [("1. Lề trang", lambda o: check_margins(doc, o)),
                      ("2. Font, cỡ chữ, căn lề, giãn dòng, thụt đầu dòng", lambda o: check_text_style(doc, o)),
                      ("3. Đề mục và MỤC LỤC", lambda o: check_headings(doc, hs, o)),
                      ("4. Chú thích hình/bảng", lambda o: check_captions(doc, caps, hs, o)),
                      ("5. Danh mục hình/bảng", lambda o: check_lists(doc, caps, o)),
                      ("6. Ngắt trang, độ nét ảnh (PDF xuất từ Docs)", lambda o: check_pdf(doc, pdf, hs, caps, o)),
                      ("7. Font lạ trong PDF", lambda o: check_fonts(pdf, o)),
                      ("8. Thuật ngữ tiếng Anh / tên riêng (để đọc và phán đoán)", lambda o: check_terms(doc, hs, o))]:
        o: list = []
        fn(o)
        sections[title] = o
    md = [f"# Kiểm tra trình bày — revision {doc.d.get('revisionId', '?')}, {len(pdf.pages)} trang", ""]
    for title, o in sections.items():
        md += [f"## {title}", ""] + ([f"- {x}" for x in o] or ["- Không phát hiện."]) + [""]
    (a.out / "trinh-bay.md").write_text("\n".join(md))
    (a.out / "trinh-bay.json").write_text(json.dumps(sections, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
