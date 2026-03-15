import os
import re
import json
import uuid
import argparse
from pathlib import Path
from typing import Iterator, Tuple, Optional, List, Dict, Any

from docx import Document
from docx.document import Document as _Document
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl

# GIU NGUYEN CAU TRUC HE THONG GOI API
import google.generativeai as genai

API_KEY = os.environ.get("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)


HEADING_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.\s+(.+?)\s*$")
HEADING_ALPHA_RE = re.compile(r"^\s*([a-zA-Z])\.\s+(.+?)\s*$")

FLOWCHART_TITLE_OPEN = "[FLOWCHART_TITLE]"
FLOWCHART_TITLE_CLOSE = "[/FLOWCHART_TITLE]"
FLOWCHART_BRANCH_OPEN = "[FLOWCHART_BRANCH]"
FLOWCHART_BRANCH_CLOSE = "[/FLOWCHART_BRANCH]"


def gen_id(prefix: str = "blk") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_block_items(parent) -> Iterator[Tuple[str, Any]]:
    """
    Duyet paragraph va table theo dung thu tu xuat hien trong tai lieu.
    Ho tro ca Document va Cell.
    """
    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    elif isinstance(parent, _Cell):
        parent_elm = parent._tc
    else:
        raise TypeError(f"Unsupported parent type: {type(parent)}")

    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield "paragraph", Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield "table", Table(child, parent)


def paragraph_text_exact(paragraph: Paragraph) -> str:
    return paragraph.text


def get_style_name(paragraph: Paragraph) -> Optional[str]:
    try:
        return paragraph.style.name
    except Exception:
        return None


def table_to_rows(table: Table) -> List[List[str]]:
    rows: List[List[str]] = []
    for row in table.rows:
        cells: List[str] = []
        for cell in row.cells:
            cell_text_parts = [paragraph_text_exact(p) for p in cell.paragraphs]
            cell_text = "\n".join(cell_text_parts)
            cells.append(cell_text)
        rows.append(cells)
    return rows


def table_to_raw_text(rows: List[List[str]]) -> str:
    return "\n".join("\t".join(cell for cell in row) for row in rows)


def is_blank_text(text: str) -> bool:
    return text.strip() == ""


def is_heading_style(paragraph: Paragraph) -> bool:
    style_name = (get_style_name(paragraph) or "").strip().lower()
    return style_name.startswith("heading")


def parse_heading_from_text(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    if not s:
        return None

    m_num = HEADING_NUM_RE.match(s)
    if m_num:
        sec_id = m_num.group(1)
        level = sec_id.count(".") + 1
        return {
            "heading_level": level,
            "section_id": sec_id,
            "title": s,
            "detected_by": "regex_numeric",
        }

    m_alpha = HEADING_ALPHA_RE.match(s)
    if m_alpha:
        sec_id = m_alpha.group(1)
        return {
            "heading_level": 99,
            "section_id": sec_id,
            "title": s,
            "detected_by": "regex_alpha",
        }

    return None


def parse_heading(paragraph: Paragraph, text: str) -> Optional[Dict[str, Any]]:
    by_text = parse_heading_from_text(text)
    if by_text is not None:
        return by_text

    if is_heading_style(paragraph):
        style_name = (get_style_name(paragraph) or "").strip().lower()
        return {
            "heading_level": 0,
            "section_id": None,
            "title": text,
            "detected_by": f"style_heading_{style_name}" if style_name else "style_heading",
        }

    return None


def build_section_path(section_stack: List[Dict[str, Any]]) -> List[str]:
    return [sec["title"] for sec in section_stack]


def update_section_stack(section_stack: List[Dict[str, Any]], heading: Dict[str, Any]) -> None:
    level = heading["heading_level"]
    while section_stack and section_stack[-1]["heading_level"] >= level:
        section_stack.pop()
    section_stack.append(heading)


def _paragraph_contains_drawing(paragraph: Paragraph) -> bool:
    try:
        return bool(paragraph._p.xpath(".//*[local-name()='drawing']"))
    except Exception:
        return False


def _collect_related_image_rids(paragraph: Paragraph) -> List[str]:
    rids: List[str] = []
    try:
        blips = paragraph._p.xpath(".//*[local-name()='blip']")
        for blip in blips:
            rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
            if rid and rid not in rids:
                rids.append(rid)
    except Exception:
        pass
    return rids


def extract_images_from_paragraph(
    paragraph: Paragraph,
    image_output_dir: Path,
    source_stem: str,
    block_order: int,
) -> List[Dict[str, Any]]:
    images: List[Dict[str, Any]] = []

    if not _paragraph_contains_drawing(paragraph):
        return images

    rids = _collect_related_image_rids(paragraph)
    if not rids:
        return images

    image_output_dir.mkdir(parents=True, exist_ok=True)

    part = paragraph.part
    img_idx = 0

    for rid in rids:
        try:
            rel = part.related_parts[rid]
            blob = rel.blob
            content_type = getattr(rel, "content_type", "") or ""
            ext = {
                "image/png": ".png",
                "image/jpeg": ".jpg",
                "image/jpg": ".jpg",
                "image/gif": ".gif",
                "image/bmp": ".bmp",
                "image/tiff": ".tiff",
                "image/x-emf": ".emf",
                "image/x-wmf": ".wmf",
                "image/svg+xml": ".svg",
            }.get(content_type, ".bin")

            img_idx += 1
            filename = f"{source_stem}_block{block_order}_img{img_idx}{ext}"
            out_path = image_output_dir / filename
            out_path.write_bytes(blob)

            images.append({
                "image_rel_id": rid,
                "image_filename": filename,
                "image_path": str(out_path),
                "image_content_type": content_type,
            })
        except Exception as e:
            images.append({
                "image_rel_id": rid,
                "image_error": str(e),
            })

    return images


def analyze_image_with_gemini(image_path: Path) -> Optional[str]:
    """
    GIU NGUYEN CAU TRUC GOI API, chi dung ket qua o field rieng.
    """
    if not API_KEY:
        return None

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = (
            "Hay mo ta ngan gon, trung tinh, khong suy dien qua muc noi dung cua hinh/anh trong tai lieu y khoa. "
            "Neu la so do/quy trinh, hay neu cac nhanh chinh va cac buoc chinh. "
            "Neu la bang/hinh minh hoa, hay mo ta nhung gi nhin thay. "
            "Tra loi bang tieng Viet."
        )

        uploaded = genai.upload_file(path=str(image_path))
        response = model.generate_content([prompt, uploaded])
        text = getattr(response, "text", None)
        return text.strip() if text else None
    except Exception:
        return None


def detect_flowchart_marker(text: str) -> Optional[str]:
    s = text.strip()
    if s == FLOWCHART_TITLE_OPEN:
        return "flowchart_title_open"
    if s == FLOWCHART_TITLE_CLOSE:
        return "flowchart_title_close"
    if s == FLOWCHART_BRANCH_OPEN:
        return "flowchart_branch_open"
    if s == FLOWCHART_BRANCH_CLOSE:
        return "flowchart_branch_close"
    return None


def make_flowchart_row(
    block_type: str,
    content_lines: List[str],
    doc_id: str,
    doc_title: str,
    source_file: str,
    block_order: int,
    paragraph_index: int,
    style_name: Optional[str],
    section_path: List[str],
) -> Dict[str, Any]:
    raw_text = "\n".join([x for x in content_lines]).strip()
    row = {
        "id": gen_id("fc"),
        "doc_id": doc_id,
        "doc_title": doc_title,
        "source_file": source_file,
        "block_order": block_order,
        "block_type": block_type,
        "source_kind": "flowchart_text",
        "paragraph_index": paragraph_index,
        "style_name": style_name,
        "section_path": section_path,
        "root_section": section_path[0] if section_path else None,
        "leaf_section": section_path[-1] if section_path else None,
        "raw_text": raw_text,
    }

    if block_type == "flowchart_branch":
        branch_name = None
        for line in content_lines:
            s = line.strip()
            if s.startswith("Tên nhánh:"):
                branch_name = s[len("Tên nhánh:"):].strip()
                break
        row["flowchart_branch_name"] = branch_name

    return row


def build_rows_from_docx(
    input_path: Path,
    doc_id: Optional[str] = None,
    keep_empty: bool = False,
    emit_document_title: bool = True,
    extract_images: bool = True,
    describe_images: bool = False,
) -> List[Dict[str, Any]]:
    doc = Document(str(input_path))
    rows: List[Dict[str, Any]] = []

    if doc_id is None:
        doc_id = input_path.stem

    source_file = input_path.name
    image_output_dir = input_path.with_suffix("")
    image_output_dir = image_output_dir.parent / f"{input_path.stem}_images"

    doc_title = input_path.stem
    first_nonempty_text: Optional[str] = None
    for kind, block in iter_block_items(doc):
        if kind == "paragraph":
            txt = paragraph_text_exact(block)
            if txt.strip():
                first_nonempty_text = txt
                doc_title = txt
                break

    section_stack: List[Dict[str, Any]] = []
    block_order = 0
    paragraph_index = 0
    table_index = 0
    document_title_emitted = False

    in_flowchart_title = False
    in_flowchart_branch = False
    flowchart_buffer_lines: List[str] = []
    flowchart_buffer_start_block_order: Optional[int] = None
    flowchart_buffer_paragraph_index: Optional[int] = None
    flowchart_buffer_style_name: Optional[str] = None
    flowchart_buffer_section_path: List[str] = []

    for kind, block in iter_block_items(doc):
        block_order += 1

        if kind == "paragraph":
            paragraph_index += 1
            raw_text = paragraph_text_exact(block)
            style_name = get_style_name(block)
            has_drawing = _paragraph_contains_drawing(block)

            marker = detect_flowchart_marker(raw_text)

            # Dang o trong FLOWCHART_TITLE
            if in_flowchart_title:
                if marker == "flowchart_title_close":
                    rows.append(
                        make_flowchart_row(
                            block_type="flowchart_title",
                            content_lines=flowchart_buffer_lines,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_file=source_file,
                            block_order=flowchart_buffer_start_block_order or block_order,
                            paragraph_index=flowchart_buffer_paragraph_index or paragraph_index,
                            style_name=flowchart_buffer_style_name,
                            section_path=flowchart_buffer_section_path,
                        )
                    )
                    in_flowchart_title = False
                    flowchart_buffer_lines = []
                    flowchart_buffer_start_block_order = None
                    flowchart_buffer_paragraph_index = None
                    flowchart_buffer_style_name = None
                    flowchart_buffer_section_path = []
                    continue
                else:
                    flowchart_buffer_lines.append(raw_text)
                    continue

            # Dang o trong FLOWCHART_BRANCH
            if in_flowchart_branch:
                if marker == "flowchart_branch_close":
                    rows.append(
                        make_flowchart_row(
                            block_type="flowchart_branch",
                            content_lines=flowchart_buffer_lines,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_file=source_file,
                            block_order=flowchart_buffer_start_block_order or block_order,
                            paragraph_index=flowchart_buffer_paragraph_index or paragraph_index,
                            style_name=flowchart_buffer_style_name,
                            section_path=flowchart_buffer_section_path,
                        )
                    )
                    in_flowchart_branch = False
                    flowchart_buffer_lines = []
                    flowchart_buffer_start_block_order = None
                    flowchart_buffer_paragraph_index = None
                    flowchart_buffer_style_name = None
                    flowchart_buffer_section_path = []
                    continue
                else:
                    flowchart_buffer_lines.append(raw_text)
                    continue

            # Bat dau FLOWCHART_TITLE
            if marker == "flowchart_title_open":
                in_flowchart_title = True
                flowchart_buffer_lines = []
                flowchart_buffer_start_block_order = block_order
                flowchart_buffer_paragraph_index = paragraph_index
                flowchart_buffer_style_name = style_name
                flowchart_buffer_section_path = build_section_path(section_stack)
                continue

            # Bat dau FLOWCHART_BRANCH
            if marker == "flowchart_branch_open":
                in_flowchart_branch = True
                flowchart_buffer_lines = []
                flowchart_buffer_start_block_order = block_order
                flowchart_buffer_paragraph_index = paragraph_index
                flowchart_buffer_style_name = style_name
                flowchart_buffer_section_path = build_section_path(section_stack)
                continue

            if is_blank_text(raw_text) and not keep_empty and not has_drawing:
                continue

            is_first_title = (
                emit_document_title
                and not document_title_emitted
                and first_nonempty_text is not None
                and raw_text == first_nonempty_text
            )

            if is_first_title:
                row: Dict[str, Any] = {
                    "id": gen_id("doc"),
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "source_file": source_file,
                    "block_order": block_order,
                    "block_type": "document_title",
                    "source_kind": "text",
                    "paragraph_index": paragraph_index,
                    "style_name": style_name,
                    "section_path": [],
                    "root_section": None,
                    "leaf_section": None,
                    "raw_text": raw_text,
                }
                rows.append(row)
                document_title_emitted = True

                root_heading = {
                    "heading_level": 0,
                    "section_id": None,
                    "title": raw_text,
                    "detected_by": "document_title_as_root",
                }
                update_section_stack(section_stack, root_heading)
                continue

            heading = parse_heading(block, raw_text)

            row_paragraph: Dict[str, Any] = {
                "id": gen_id("p"),
                "doc_id": doc_id,
                "doc_title": doc_title,
                "source_file": source_file,
                "block_order": block_order,
                "block_type": "paragraph",
                "source_kind": "text",
                "paragraph_index": paragraph_index,
                "style_name": style_name,
                "raw_text": raw_text,
            }

            if heading is not None:
                update_section_stack(section_stack, heading)
                row_paragraph["block_type"] = "section_header"
                row_paragraph["heading_level"] = heading["heading_level"]
                row_paragraph["section_id"] = heading.get("section_id")
                row_paragraph["heading_detected_by"] = heading.get("detected_by")

            path = build_section_path(section_stack)
            row_paragraph["section_path"] = path
            row_paragraph["root_section"] = path[0] if path else None
            row_paragraph["leaf_section"] = path[-1] if path else None
            rows.append(row_paragraph)

            if extract_images and has_drawing:
                extracted = extract_images_from_paragraph(
                    paragraph=block,
                    image_output_dir=image_output_dir,
                    source_stem=input_path.stem,
                    block_order=block_order,
                )

                for img in extracted:
                    image_row: Dict[str, Any] = {
                        "id": gen_id("img"),
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "source_file": source_file,
                        "block_order": block_order,
                        "block_type": "image",
                        "source_kind": "image",
                        "paragraph_index": paragraph_index,
                        "section_path": path,
                        "root_section": path[0] if path else None,
                        "leaf_section": path[-1] if path else None,
                        "raw_text": "",
                        "image_filename": img.get("image_filename"),
                        "image_path": img.get("image_path"),
                        "image_content_type": img.get("image_content_type"),
                        "image_rel_id": img.get("image_rel_id"),
                    }

                    if "image_error" in img:
                        image_row["image_error"] = img["image_error"]

                    if describe_images and img.get("image_path"):
                        desc = analyze_image_with_gemini(Path(img["image_path"]))
                        if desc:
                            image_row["image_ai_description"] = desc

                    rows.append(image_row)

        elif kind == "table":
            table_index += 1
            table_rows = table_to_rows(block)
            raw_text = table_to_raw_text(table_rows)

            if is_blank_text(raw_text) and not keep_empty:
                continue

            path = build_section_path(section_stack)
            row_table = {
                "id": gen_id("tbl"),
                "doc_id": doc_id,
                "doc_title": doc_title,
                "source_file": source_file,
                "block_order": block_order,
                "block_type": "table",
                "source_kind": "table",
                "table_index": table_index,
                "section_path": path,
                "root_section": path[0] if path else None,
                "leaf_section": path[-1] if path else None,
                "raw_text": raw_text,
                "table_rows": table_rows,
            }
            rows.append(row_table)

    # Neu file ket thuc khi dang o trong marker ma chua dong
    if in_flowchart_title and flowchart_buffer_lines:
        rows.append(
            make_flowchart_row(
                block_type="flowchart_title",
                content_lines=flowchart_buffer_lines,
                doc_id=doc_id,
                doc_title=doc_title,
                source_file=source_file,
                block_order=flowchart_buffer_start_block_order or block_order,
                paragraph_index=flowchart_buffer_paragraph_index or paragraph_index,
                style_name=flowchart_buffer_style_name,
                section_path=flowchart_buffer_section_path,
            )
        )

    if in_flowchart_branch and flowchart_buffer_lines:
        rows.append(
            make_flowchart_row(
                block_type="flowchart_branch",
                content_lines=flowchart_buffer_lines,
                doc_id=doc_id,
                doc_title=doc_title,
                source_file=source_file,
                block_order=flowchart_buffer_start_block_order or block_order,
                paragraph_index=flowchart_buffer_paragraph_index or paragraph_index,
                style_name=flowchart_buffer_style_name,
                section_path=flowchart_buffer_section_path,
            )
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Doc .docx va xuat JSONL block-level, neu gap anh thi trich anh va tao block image."
    )
    parser.add_argument("--input", required=False, help="Duong dan file .docx dau vao")
    parser.add_argument("--output", required=False, help="Duong dan file .jsonl dau ra")
    parser.add_argument("--doc-id", default=None, help="doc_id tuy chon")
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Giu lai block rong thay vi bo qua",
    )
    parser.add_argument(
        "--no-document-title",
        action="store_true",
        help="Khong xuat block document_title rieng cho dong tieu de dau tien",
    )
    parser.add_argument(
        "--no-extract-images",
        action="store_true",
        help="Khong trich anh tu file Word",
    )
    parser.add_argument(
        "--describe-images",
        action="store_true",
        help="Dung Gemini de mo ta anh vao field image_ai_description",
    )
    args = parser.parse_args()

    input_file = args.input
    output_file = args.output

    if not input_file:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        input_file = filedialog.askopenfilename(
            title="Chon file Word de xu ly",
            filetypes=[("Word Documents", "*.docx"), ("All Files", "*.*")],
        )

        if not input_file:
            print("Ban chua chon file nao. Ket thuc chuong trinh.")
            return

    input_path = Path(input_file)

    if not output_file:
        output_path = input_path.with_suffix(".jsonl")
    else:
        output_path = Path(output_file)

    if input_path.suffix.lower() != ".docx":
        raise ValueError("Script nay chi nhan file .docx")

    print(f"Dang xu ly file: {input_path}...")
    rows = build_rows_from_docx(
        input_path=input_path,
        doc_id=args.doc_id,
        keep_empty=args.keep_empty,
        emit_document_title=not args.no_document_title,
        extract_images=not args.no_extract_images,
        describe_images=args.describe_images,
    )
    write_jsonl(output_path, rows)

    print(f"[OK] Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()