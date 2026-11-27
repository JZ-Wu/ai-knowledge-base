"""从论文 PDF 里按图注裁出原图，供 paper card 引用。

两个子命令：

  extract  把一个 KB 的 papers/<paper>.pdf 里每张 "Figure N / Fig. N" 裁成 PNG，
           连同 index.json（页码、裁剪框、图注原文）写到 papers/figures/<paper>/。
           这是可再生的中间产物（.gitignore 忽略），裁完要逐张打开检查。

  export   把选中的几张图按目标宽度重新渲染、在 PNG/JPEG 里取小的，拷到卡片旁边的
           assets 目录（这些才入库）。卡片里用相对路径 assets/<paper>/<文件名> 引用，
           构建时会转成 /kb/<slug>/... 的绝对路径。

用法：
  python scripts/extract_figures.py extract <slug> [paper ...] [--dpi 150] [--with-caption]
  python scripts/extract_figures.py export  <slug> <paper> 1 2 5 --to <相对 KB 根的目录>
                                            [--crop N=x0,y0,x1,y1] [--width 1600]

例（卡片在 knowledge_bases/<slug>/paper-cards/<topic>/<paper>.md）：
  python scripts/extract_figures.py extract <slug> <paper>
  python scripts/extract_figures.py export <slug> <paper> 1 2 6 --to paper-cards/<topic>/assets/<paper>

裁剪思路：
  1. 逐行找图注：行首是 "Figure N" / "Fig. N"，编号后紧跟 ':' '.' 或 '|'（排除正文里
     "Fig. 3 shows ..." 这种引用）。同一块里后续对齐的行算作图注续行，所以并排的两张图
     各自的图注能分开。
  2. 定栏：图注居中的按通栏图处理；否则以图注自身的横向范围为准（两栏论文里就是那一栏，
     正文环绕的小图就是图注那一块）。
  3. 定上界：取以下几处里最靠下的：页眉、图注上方本栏内最近的一段正文、上方别的图注、
     上方表格的末尾。
  4. 收集上界和图注之间、本栏内的位图与矢量图形（get_image_info / get_drawings），去掉
     页面大小的背景框和表格线；从紧挨图注的图形开始，按竖直间隔（CLUSTER_GAP）向上聚类，
     再并入其中的小字标注。找不到图形时退回 "上界 → 图注" 整块区域。
  图注在图上方的（通常是表格）不处理。启发式会出错（子图被截、带进正文、两图粘连），
  所以导出前必须看图；框不对就在 export 时用 --crop 手动给框（PDF point，页面坐标，
  可参考 index.json 里的 rect 微调）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
KB_ROOT = ROOT / "knowledge_bases"

CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s*(\d+)\s*[:.|]", re.IGNORECASE)
HEADER_MARGIN = 40      # pt：页眉页脚带，忽略这里的图形
MIN_GRAPHIC_AREA = 30   # pt²：比这小的矢量碎片忽略
BODY_MIN_CHARS = 120    # 正文段落的最少字数
PAD = 4                 # pt：裁剪框外扩

pymupdf.TOOLS.mupdf_display_errors(False)


# ── 文本结构 ──────────────────────────────────────────────────────────────

def _lines_and_blocks(page):
    """返回 (lines, blocks)。line/block 都是 dict：rect, text, size, nlines, bid。"""
    lines, blocks = [], []
    for bid, b in enumerate(page.get_text("dict")["blocks"]):
        if b.get("type") != 0:
            continue
        btext, sizes, n = [], [], 0
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in spans)
            size = sum(s["size"] * len(s["text"]) for s in spans) / max(1, sum(len(s["text"]) for s in spans))
            lines.append({"rect": pymupdf.Rect(ln["bbox"]), "text": text, "size": size, "bid": bid})
            btext.append(text)
            sizes.append(size)
            n += 1
        if n:
            blocks.append({"rect": pymupdf.Rect(b["bbox"]), "text": " ".join(btext),
                           "size": sum(sizes) / len(sizes), "nlines": n, "bid": bid})
    return lines, blocks


def _body_size(doc) -> float:
    c = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    c[round(s["size"] * 2) / 2] += len(s["text"].strip())
    return c.most_common(1)[0][0] if c else 10.0


def _captions(lines):
    """返回 [(fig_num, Rect, text)]。"""
    out, used = [], set()
    for i, ln in enumerate(lines):
        m = CAPTION_RE.match(ln["text"])
        if not m or i in used:
            continue
        rect, texts = pymupdf.Rect(ln["rect"]), [ln["text"]]
        last = ln["rect"]
        for j in range(i + 1, len(lines)):
            nx = lines[j]
            if nx["bid"] != ln["bid"]:
                continue
            r = nx["rect"]
            if CAPTION_RE.match(nx["text"]):
                break
            if r.y0 < last.y0 - 1 or r.y0 - last.y1 > 1.6 * max(last.height, 6):
                continue
            if r.x0 < ln["rect"].x0 - 8 or r.x0 > ln["rect"].x1:   # 不在这条图注的栏里（并排的另一张图）
                continue
            rect |= r
            texts.append(nx["text"])
            last = r
            used.add(j)
        out.append((int(m.group(1)), rect, " ".join(" ".join(texts).split())))
    return out


# ── 裁剪框 ────────────────────────────────────────────────────────────────

TABLE_RE = re.compile(r"^\s*(?:Table|TABLE)\s*([0-9]+|[IVXL]+)\b")   # 抽取文本常把空格吞掉："Table1."
CLUSTER_GAP = 40        # pt：图形元素之间超过这个竖直间隔，就不再算同一张图


def _ovr(r: pymupdf.Rect, x0: float, x1: float) -> float:
    """r 与 [x0, x1] 的水平重叠，占两者中较窄者宽度的比例。"""
    ov = min(r.x1, x1) - max(r.x0, x0)
    return max(0.0, ov) / max(min(r.width, x1 - x0), 1e-6)


def _column(cap: pymupdf.Rect, text_x0: float, text_x1: float):
    """搜索图形的横向带：以图注自身的横向范围为准（两栏论文里就是那一栏，
    正文环绕的小图就是图注那一块）。图注居中的按通栏图处理。"""
    tw = text_x1 - text_x0
    centered = abs((cap.x0 + cap.x1) / 2 - (text_x0 + text_x1) / 2) < 0.06 * tw
    if centered:
        return text_x0 - 10, text_x1 + 10
    return max(text_x0 - 10, cap.x0 - 15), min(text_x1 + 10, cap.x1 + 15)


def _is_rule(r: pymupdf.Rect, x0: float, x1: float) -> bool:
    """表格线 / 分隔线：很扁、又占了这一栏大半宽度的横线。"""
    return r.height < 1.5 and r.width > 0.6 * (x1 - x0)


def figure_rect(page, cap, blocks, body_size, text_x0, text_x1, text_y0, text_y1,
                other_caps=(), table_caps=()) -> pymupdf.Rect:
    x0, x1 = _column(cap, text_x0, text_x1)
    ph = page.rect.height

    def is_body(b):
        return (len(b["text"]) >= BODY_MIN_CHARS and b["nlines"] >= 2
                and abs(b["size"] - body_size) <= 0.75 and _ovr(b["rect"], x0, x1) >= 0.5
                and not CAPTION_RE.match(b["text"]))

    # 1. 上界：页眉线、上方最近的正文段落、上方别的图注
    top = max(HEADER_MARGIN, min(text_y0, cap.y0 - 20))
    for b in blocks:
        if b["rect"].y1 <= cap.y0 + 1 and is_body(b):
            top = max(top, b["rect"].y1)
    for oc in other_caps:                      # 上方另一张图的图注：那张图在图注之上
        # 只要横向有交叠就算（通栏图的图注常常很短、居中，和本栏只交叠一小段）
        if oc.y1 <= cap.y0 + 1 and min(oc.x1, x1) - max(oc.x0, x0) > 5:
            top = max(top, oc.y1)

    graphics = []
    for i in page.get_image_info():
        graphics.append((pymupdf.Rect(i["bbox"]), "img"))
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.get_area() < MIN_GRAPHIC_AREA and (r.width < 3 or r.height < 3):
            continue
        graphics.append((r, "draw"))

    for tc in table_caps:                      # 上方表格：表题若在表格上方，表格正文到它下方结束
        if tc.y1 > cap.y0 + 1 or _ovr(tc, x0, x1) < 0.3:
            continue
        end = tc.y1
        elems = [(b["rect"], "text") for b in blocks if b["rect"].y0 >= tc.y1 - 1 and b["rect"].y1 <= cap.y0]
        elems += [(r, k) for r, k in graphics if r.y0 >= tc.y1 - 1 and r.y1 <= cap.y0]
        for r, kind in sorted(elems, key=lambda e: e[0].y0):
            if _ovr(r, x0, x1) < 0.5:
                continue
            if r.y0 > end + 7:
                break
            if kind == "img" or (kind == "draw" and not _is_rule(r, x0, x1)):
                break                          # 紧跟表题的是图形 → 表格在表题上方，表题就是边界
            end = max(end, r.y1)
        top = max(top, end)

    # 2. 候选图形：和 [top, 图注] 这段相交、在本栏内；接近整页大小又越过图注的（背景框）不要；
    #    带裁剪路径的位图边界会越界，照收，最后统一截断。
    cands = []
    for r, kind in graphics:
        pagey = r.width > 0.8 * page.rect.width or r.height > 0.6 * ph
        if r.is_empty or r.y1 <= top + 2 or r.y0 >= cap.y0 - 2 or (pagey and r.y1 > cap.y0 + 8):
            continue
        if _ovr(r, x0, x1) < 0.3 or _is_rule(r, x0, x1):
            continue
        cands.append(r)

    # 3. 从紧挨图注的图形开始，向上按间隔聚类；隔得太远的（上方另一块内容）不要。
    region = None
    if cands:
        cands.sort(key=lambda r: -r.y1)
        near = [r for r in cands if r.y1 >= cands[0].y1 - CLUSTER_GAP]
        region = pymupdf.Rect(near[0])
        for r in near[1:]:
            region |= r
        changed = True
        while changed:
            changed = False
            for r in cands:
                if not region.contains(r) and r.y1 >= region.y0 - CLUSTER_GAP and r.y0 <= region.y1:
                    region |= r
                    changed = True
    if region is None:
        region = pymupdf.Rect(x0 + 10, top, x1 - 10, cap.y0)

    for b in blocks:   # 图里的小字（坐标轴、子图标签）
        r = b["rect"]
        if r.y0 >= top - 1 and r.y1 <= cap.y0 + 1 and _ovr(r, x0, x1) >= 0.5 and not is_body(b):
            small = b["size"] <= body_size - 0.5          # 坐标轴、子图标签一般比正文小
            inside = (region + (-6, -6, 6, 6)).contains(r)
            if (small and r.intersects(region + (-20, -20, 20, 20))) or inside:
                region |= r
    region = pymupdf.Rect(max(region.x0, x0), max(region.y0, top), min(region.x1, x1), min(region.y1, cap.y0))
    out = region + (-PAD, -PAD, PAD, PAD)
    out.y1 = min(out.y1, cap.y0 - 0.5)                   # 不带进图注的第一行
    out.y0 = max(out.y0, top)
    for b in blocks:                                     # 外扩的留白不压到图外的文字（作者行、正文末行）
        r = b["rect"]
        # 从图上方开始、压进图顶部的正文字号文本（带裁剪框的位图边界会越过它）
        if (r.y0 < region.y0 - 1 and out.y0 < r.y1 <= region.y0 + 0.25 * region.height
                and _ovr(r, x0, x1) >= 0.3 and b["size"] > body_size - 0.5):
            out.y0 = max(out.y0, r.y1 + 0.5)
    return out


def _text_extent(doc, body_size):
    """版心：正文段落的左右边界，以及正文区的上下边界（用来切掉页眉页脚）。"""
    xs0, xs1, tops, bots = [], [], [], []
    for page in doc:
        body = [b for b in _lines_and_blocks(page)[1] if b["nlines"] >= 3 and abs(b["size"] - body_size) <= 0.75]
        for b in body:
            xs0.append(b["rect"].x0)
            xs1.append(b["rect"].x1)
        if body:
            tops.append(min(b["rect"].y0 for b in body))
            bots.append(max(b["rect"].y1 for b in body))
    w, h = doc[0].rect.width, doc[0].rect.height
    if not xs0:
        return 0.08 * w, 0.92 * w, HEADER_MARGIN, h - HEADER_MARGIN
    xs0.sort(); xs1.sort(); tops.sort(); bots.sort()
    return (xs0[len(xs0) // 10], xs1[-(len(xs1) // 10) - 1],
            tops[0] - 8, bots[-1] + 8)


# ── 子命令 ────────────────────────────────────────────────────────────────

def cmd_extract(args) -> int:
    papers_dir = KB_ROOT / args.slug / "papers"
    pdfs = sorted(papers_dir.glob("*.pdf")) if not args.papers else [papers_dir / f"{p}.pdf" for p in args.papers]
    rc = 0
    for pdf in pdfs:
        if not pdf.exists():
            print(f"[miss] {pdf}", file=sys.stderr)
            rc = 1
            continue
        name = pdf.stem
        out_dir = papers_dir / "figures" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob(f"{name}_fig*.png"):
            old.unlink()
        doc = pymupdf.open(pdf)
        body = _body_size(doc)
        tx0, tx1, ty0, ty1 = _text_extent(doc, body)
        index, seen = [], set()
        for pno, page in enumerate(doc, start=1):
            lines, blocks = _lines_and_blocks(page)
            caps = _captions(lines)
            bidr = {b["bid"]: b["rect"] for b in blocks}
            tcaps = [bidr.get(ln["bid"], ln["rect"]) for ln in lines if TABLE_RE.match(ln["text"])]
            for num, cap, text in caps:
                if num in seen:
                    continue
                seen.add(num)
                others = [c for n2, c, _ in caps if c != cap]
                rect = figure_rect(page, cap, blocks, body, tx0, tx1, ty0, ty1, others, tcaps)
                if args.with_caption:
                    rect |= cap + (-PAD, -PAD, PAD, PAD)
                fn = out_dir / f"{name}_fig{num}.png"
                page.get_pixmap(clip=rect, dpi=args.dpi).save(fn)
                index.append({"fig": num, "page": pno, "rect": [round(v, 1) for v in rect],
                              "caption": text[:800], "file": fn.name})
        doc.close()
        index.sort(key=lambda e: e["fig"])
        (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[ok] {args.slug}/{name}: figures {[e['fig'] for e in index]} -> {out_dir.relative_to(ROOT).as_posix()}")
    return rc


def cmd_export(args) -> int:
    kb = KB_ROOT / args.slug
    src_dir = kb / "papers" / "figures" / args.paper
    index = {e["fig"]: e for e in json.loads((src_dir / "index.json").read_text(encoding="utf-8"))}
    crops = {}
    for c in args.crop or []:
        k, v = c.split("=")
        crops[int(k)] = pymupdf.Rect([float(t) for t in v.split(",")])
    to = args.to.replace("\\", "/")
    for prefix in (f"knowledge_bases/{args.slug}/", f"{args.slug}/"):
        if to.startswith(prefix):              # 常见误用：多带了 KB 前缀
            to = to[len(prefix):]
    dest = kb / to
    dest.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(kb / "papers" / f"{args.paper}.pdf")
    for n in args.figs:
        if n not in index:
            print(f"[miss] fig {n} not in index", file=sys.stderr)
            continue
        e = index[n]
        rect = crops.get(n, pymupdf.Rect(e["rect"]))
        page = doc[e["page"] - 1]
        dpi = max(72, min(220, int(args.width / max(rect.width, 1) * 72)))
        pix = page.get_pixmap(clip=rect, dpi=dpi)
        png = dest / f"{args.paper}_fig{n}.png"
        jpg = dest / f"{args.paper}_fig{n}.jpg"
        pix.save(png)
        pix.save(jpg, jpg_quality=85)
        keep, drop = (png, jpg) if png.stat().st_size <= jpg.stat().st_size * 1.3 else (jpg, png)
        drop.unlink()
        rel = keep.relative_to(kb).as_posix()
        print(f"[ok] fig {n} p{e['page']} -> {rel} ({keep.stat().st_size // 1024} KB)  url: /kb/{args.slug}/{rel}")
    doc.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("slug")
    e.add_argument("papers", nargs="*")
    e.add_argument("--dpi", type=int, default=150)
    e.add_argument("--with-caption", action="store_true")
    x = sub.add_parser("export")
    x.add_argument("slug")
    x.add_argument("paper")
    x.add_argument("figs", nargs="+", type=int)
    x.add_argument("--to", required=True)
    x.add_argument("--crop", action="append", help="N=x0,y0,x1,y1（PDF point）手动指定裁剪框")
    x.add_argument("--width", type=int, default=1600)
    args = ap.parse_args()
    return cmd_extract(args) if args.cmd == "extract" else cmd_export(args)


if __name__ == "__main__":
    sys.exit(main())
