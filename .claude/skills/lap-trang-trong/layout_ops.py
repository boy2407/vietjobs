"""Layout-only edits to the thesis Google Doc, used by /lap-trang-trong.

Every edit subcommand fetches the Doc, finds its paragraphs by text (never by a
stale index), and sends one batchUpdate pinned to the revision it just read, so
an edit the author makes in between makes the call fail instead of landing in
the wrong place. Text is never changed: only where a figure sits, its size, its
line spacing, and whether a table may split.

    /usr/bin/python3 layout_ops.py fig-down "Hình 4.3:" "Mốc này là trần" [--dry-run]
    /usr/bin/python3 layout_ops.py fig-up "Hình 4.2:" "Mô hình đa nhiệm dùng" [--dry-run]
    /usr/bin/python3 layout_ops.py resize "Hình 4.4:" 0.88 [--dry-run]
    /usr/bin/python3 layout_ops.py img-spacing [--dry-run]
    /usr/bin/python3 layout_ops.py table-keep "Bảng 4.7:" on|off [--dry-run]
    .venv/bin/python layout_ops.py measure-pdf bao-cao.pdf [--min 0.10]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile

DOC_ID = "18Dee72OQjqRkTHYu-vMBZmSZ1FKdpAOzrM3lQlo3pTw"
MIN_SCALE = 0.8  # below this the 6-7 pt chart labels stop being readable in print
STYLE_KEYS = ["alignment", "indentFirstLine", "indentStart", "indentEnd", "keepWithNext",
              "keepLinesTogether", "spaceAbove", "spaceBelow", "lineSpacing", "namedStyleType"]
# body area of an A4 page in pt (top margin 3 cm, bottom margin 3.5 cm + footer)
BODY_TOP, BODY_BOTTOM, PAGE_H = 80, 745, 842


def gws(*args: str) -> str:
    out = subprocess.run(["gws", *args], capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr or out.stdout)
    return out.stdout


def fetch() -> dict:
    raw = gws("docs", "documents", "get", "--params", json.dumps({"documentId": DOC_ID}))
    return json.loads(raw[raw.index("{"):])


def send(doc: dict, reqs: list, dry: bool) -> None:
    body = {"requests": reqs, "writeControl": {"requiredRevisionId": doc["revisionId"]}}
    if dry:
        print(json.dumps(body, ensure_ascii=False, indent=1))
        return
    if not reqs:
        print("nothing to change")
        return
    out = gws("docs", "documents", "batchUpdate", "--params",
              json.dumps({"documentId": DOC_ID}), "--json", json.dumps(body))
    if '"error"' in out:
        sys.exit(out)
    print(f"sent {len(reqs)} requests on revision {doc['revisionId'][:12]}…")


def text(el: dict) -> str:
    return "".join(e.get("textRun", {}).get("content", "") for e in el["paragraph"]["elements"])


def paragraphs(doc: dict) -> list:
    return [e for e in doc["body"]["content"] if "paragraph" in e]


def one(doc: dict, prefix: str) -> dict:
    hits = [e for e in paragraphs(doc) if text(e).startswith(prefix)]
    if len(hits) != 1:
        sys.exit(f"{prefix!r}: {len(hits)} paragraphs start with this, need exactly 1")
    return hits[0]


def figure(doc: dict, caption: str) -> tuple:
    """(image paragraph, caption paragraph, embedded object) for a 'Hình n.m:' caption."""
    P = paragraphs(doc)
    cap = one(doc, caption)
    img = P[P.index(cap) - 1]
    els = img["paragraph"]["elements"]
    if not (len(els) == 2 and "inlineObjectElement" in els[0]):
        sys.exit(f"the paragraph above {caption!r} is not a lone image")
    oid = els[0]["inlineObjectElement"]["inlineObjectId"]
    return img, cap, doc["inlineObjects"][oid]["inlineObjectProperties"]["embeddedObject"]


def style(el: dict) -> dict:
    ps = el["paragraph"]["paragraphStyle"]
    return {k: ps[k] for k in STYLE_KEYS if k in ps}


def insert_figure(at: int, img: dict, cap: dict, emb: dict, in_list: bool) -> list:
    """Requests that rebuild image + caption as two new paragraphs at index `at`
    (the end of a paragraph, before its newline)."""
    ct = text(cap).rstrip("\n")
    fields = ",".join(STYLE_KEYS)
    reqs = [{"insertText": {"location": {"index": at}, "text": "\n\n" + ct}},
            {"updateTextStyle": {"range": {"startIndex": at + 1, "endIndex": at + 2 + len(ct)},
                                 "textStyle": {}, "fields": "bold,italic,foregroundColor,backgroundColor"}}]
    if in_list:  # new paragraphs inherit the target's bullet: the Hình 4.1 "6./7." bug
        reqs.append({"deleteParagraphBullets": {"range": {"startIndex": at + 1, "endIndex": at + 2 + len(ct)}}})
    reqs += [{"updateParagraphStyle": {"range": {"startIndex": at + 1, "endIndex": at + 2},
                                       "paragraphStyle": style(img), "fields": fields}},
             {"updateParagraphStyle": {"range": {"startIndex": at + 2, "endIndex": at + 3},
                                       "paragraphStyle": style(cap), "fields": fields}},
             {"insertInlineImage": {"location": {"index": at + 1}, "uri": emb["imageProperties"]["contentUri"],
                                    "objectSize": {"width": emb["size"]["width"], "height": emb["size"]["height"]}}}]
    return reqs


def move_figure(doc: dict, caption: str, target: str, down: bool) -> list:
    img, cap, emb = figure(doc, caption)
    tgt = one(doc, target)
    if down and tgt["startIndex"] < cap["endIndex"]:
        sys.exit("fig-down: the target paragraph is above the figure; use fig-up")
    if not down and tgt["endIndex"] > img["startIndex"]:
        sys.exit("fig-up: the target paragraph is below the figure; use fig-down")
    if tgt["paragraph"]["paragraphStyle"].get("namedStyleType", "").startswith("HEADING"):
        sys.exit("target is a heading: a figure never sits between a heading and its first paragraph")
    at = tgt["endIndex"] - 1
    ins = insert_figure(at, img, cap, emb, bool(tgt["paragraph"].get("bullet")))
    delete = [{"deleteContentRange": {"range": {"startIndex": img["startIndex"], "endIndex": cap["endIndex"]}}}]
    # edit the later range first so the earlier indices stay valid
    return ins + delete if down else delete + ins


def resize(doc: dict, caption: str, scale: float) -> list:
    if scale < MIN_SCALE:
        sys.exit(f"scale {scale} < {MIN_SCALE}: labels would be unreadable; move text instead")
    img, _, emb = figure(doc, caption)
    i = img["paragraph"]["elements"][0]["startIndex"]
    w, h = emb["size"]["width"]["magnitude"], emb["size"]["height"]["magnitude"]
    print(f"{caption} {w:.0f}x{h:.0f} pt -> {w*scale:.0f}x{h*scale:.0f} pt", file=sys.stderr)
    return [{"deleteContentRange": {"range": {"startIndex": i, "endIndex": i + 1}}},
            {"insertInlineImage": {"location": {"index": i}, "uri": emb["imageProperties"]["contentUri"],
                                   "objectSize": {"width": {"magnitude": round(w * scale, 1), "unit": "PT"},
                                                  "height": {"magnitude": round(h * scale, 1), "unit": "PT"}}}}]


def img_spacing(doc: dict) -> list:
    """Line spacing 1.0 on every paragraph holding only an image (figures, equations):
    at 1.5 the image line grows by half its height and no longer fits the page."""
    reqs = []
    for e in paragraphs(doc):
        p = e["paragraph"]
        if (e["startIndex"] > 1000 and any("inlineObjectElement" in x for x in p["elements"])
                and not text(e).strip() and p["paragraphStyle"].get("lineSpacing") != 100):
            reqs.append({"updateParagraphStyle": {"range": {"startIndex": e["startIndex"], "endIndex": e["endIndex"]},
                                                  "paragraphStyle": {"lineSpacing": 100}, "fields": "lineSpacing"}})
    print(f"{len(reqs)} image paragraphs at 1.5 -> 1.0", file=sys.stderr)
    return reqs


def table_keep(doc: dict, caption: str, keep: bool) -> list:
    """on: every row keeps with the next, so the table moves whole.
    off: only the header keeps with the first body row, so the table may split."""
    c = doc["body"]["content"]
    i = c.index(one(doc, caption))
    tb = next((x for x in c[i + 1:i + 3] if "table" in x), None)
    if tb is None:
        sys.exit(f"no table right below {caption!r}")
    rows = tb["table"]["tableRows"]
    reqs = []
    for r, row in enumerate(rows):
        want = r < len(rows) - 1 and (keep or r == 0)
        for cell in row["tableCells"]:
            for p in cell["content"]:
                if "paragraph" in p and bool(p["paragraph"]["paragraphStyle"].get("keepWithNext")) != want:
                    reqs.append({"updateParagraphStyle": {
                        "range": {"startIndex": p["startIndex"], "endIndex": p["endIndex"]},
                        "paragraphStyle": {"keepWithNext": want}, "fields": "keepWithNext"}})
    return reqs


def measure_pdf(pdf: str, minimum: float, offset: int) -> None:
    """Blank share of the body area per page of the Docs PDF export (cross-check only:
    the editor paginates differently)."""
    from PIL import Image  # .venv only
    import glob
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "30", "-gray", pdf, f"{d}/g"], check=True)
        for f in sorted(glob.glob(f"{d}/g-*.pgm"), key=lambda x: int(re.findall(r"(\d+)\.pgm", x)[0])):
            n = int(re.findall(r"(\d+)\.pgm", f)[0])
            im = Image.open(f)
            w, h = im.size
            px, s = im.load(), h / PAGE_H
            top, bot = int(BODY_TOP * s), int(BODY_BOTTOM * s)
            last = top
            for y in range(top, bot):
                if any(px[x, y] < 200 for x in range(int(w * .15), int(w * .92))):
                    last = y
            blank = (bot - last) / (bot - top)
            if blank > minimum:
                nxt = subprocess.run(["pdftotext", "-f", str(n + 1), "-l", str(n + 1), pdf, "-"],
                                     capture_output=True, text=True).stdout.strip().split("\n")[0][:60]
                print(f"PDF {n} (in {n - offset}) {blank:.0%} | next page starts: {nxt}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fig-down", "fig-up"):
        s = sub.add_parser(name); s.add_argument("caption"); s.add_argument("target")
    s = sub.add_parser("resize"); s.add_argument("caption"); s.add_argument("scale", type=float)
    sub.add_parser("img-spacing")
    s = sub.add_parser("table-keep"); s.add_argument("caption"); s.add_argument("mode", choices=["on", "off"])
    s = sub.add_parser("measure-pdf"); s.add_argument("pdf")
    s.add_argument("--min", type=float, default=0.10); s.add_argument("--offset", type=int, default=12)
    for p in sub.choices.values():
        p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "measure-pdf":
        return measure_pdf(a.pdf, a.min, a.offset)
    doc = fetch()
    reqs = {"fig-down": lambda: move_figure(doc, a.caption, a.target, True),
            "fig-up": lambda: move_figure(doc, a.caption, a.target, False),
            "resize": lambda: resize(doc, a.caption, a.scale),
            "img-spacing": lambda: img_spacing(doc),
            "table-keep": lambda: table_keep(doc, a.caption, a.mode == "on")}[a.cmd]()
    send(doc, reqs, a.dry_run)


if __name__ == "__main__":
    main()
