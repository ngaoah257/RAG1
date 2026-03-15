import re
import json
import uuid
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


SENTENCE_SPLIT_RE = re.compile(r"(?<=[\.\!\?\:;])\s+")
WHITESPACE_RE = re.compile(r"\s+")
BULLET_RE = re.compile(r"^\s*[-+•]\s+")
LEADIN_RE = re.compile(r".*[:：]\s*$")


def gen_id(prefix: str = "chunk") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"Lỗi JSON ở dòng {line_no}: {e}") from e
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_for_length_only(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def split_sentences(text: str) -> List[str]:
    t = text.strip()
    if not t:
        return []
    parts = SENTENCE_SPLIT_RE.split(t)
    return [p.strip() for p in parts if p.strip()]


def is_bullet_text(text: str) -> bool:
    return bool(BULLET_RE.match(text.strip()))


def is_leadin_text(text: str) -> bool:
    return bool(LEADIN_RE.match(text.strip()))


def same_section_path(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return (a.get("section_path") or []) == (b.get("section_path") or [])


def safe_text_len(text: str) -> int:
    return len(normalize_for_length_only(text))


def chunk_text_by_sentences(
    text: str,
    max_chars: int = 900,
    overlap_sentences: int = 1,
) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[str] = []
    current: List[str] = []

    def current_len(items: List[str]) -> int:
        return len(normalize_for_length_only(" ".join(items)))

    i = 0
    while i < len(sentences):
        sent = sentences[i]

        if not current:
            current.append(sent)
            i += 1
            continue

        candidate = current + [sent]
        if current_len(candidate) <= max_chars:
            current.append(sent)
            i += 1
            continue

        chunks.append(" ".join(current).strip())

        if overlap_sentences > 0:
            current = current[-overlap_sentences:]
        else:
            current = []

        if current_len([sent]) > max_chars:
            chunks.append(sent.strip())
            current = []
            i += 1
        elif not current:
            current = [sent]
            i += 1

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c.strip()]


def chunk_table_rows(
    table_rows: List[List[str]],
    max_chars: int = 1200,
) -> List[Dict[str, Any]]:
    if not table_rows:
        return []

    serialized_rows = ["\t".join(cell for cell in row) for row in table_rows]
    if len(serialized_rows) == 1:
        return [{
            "text": serialized_rows[0],
            "row_start": 1,
            "row_end": 1,
        }]

    header = serialized_rows[0]
    body = serialized_rows[1:]

    chunks: List[Dict[str, Any]] = []
    current_rows: List[str] = [header]
    current_start = 2
    current_end = 1

    def block_len(rows: List[str]) -> int:
        return len(normalize_for_length_only("\n".join(rows)))

    for idx, row_text in enumerate(body, start=2):
        candidate = current_rows + [row_text]
        if block_len(candidate) <= max_chars:
            current_rows.append(row_text)
            current_end = idx
        else:
            chunks.append({
                "text": "\n".join(current_rows).strip(),
                "row_start": current_start,
                "row_end": current_end if current_end >= current_start else current_start,
            })
            current_rows = [header, row_text]
            current_start = idx
            current_end = idx

    if current_rows:
        chunks.append({
            "text": "\n".join(current_rows).strip(),
            "row_start": current_start,
            "row_end": current_end if current_end >= current_start else current_start,
        })

    return chunks


def build_chunk_record(
    parent_row: Dict[str, Any],
    chunk_text: str,
    chunk_index_in_row: int,
    total_chunks_in_row: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    record = {
        "id": gen_id("chunk"),
        "doc_id": parent_row.get("doc_id"),
        "doc_title": parent_row.get("doc_title"),
        "source_file": parent_row.get("source_file"),
        "parent_block_id": parent_row.get("id"),
        "parent_block_type": parent_row.get("block_type"),
        "section_path": parent_row.get("section_path", []),
        "root_section": parent_row.get("root_section"),
        "leaf_section": parent_row.get("leaf_section"),
        "source_kind": parent_row.get("source_kind"),
        "chunk_index_in_block": chunk_index_in_row,
        "chunk_count_in_block": total_chunks_in_row,
        "text": chunk_text,
    }

    if "section_id" in parent_row:
        record["section_id"] = parent_row.get("section_id")
    if "heading_level" in parent_row:
        record["heading_level"] = parent_row.get("heading_level")
    if "table_index" in parent_row:
        record["table_index"] = parent_row.get("table_index")
    if "paragraph_index" in parent_row:
        record["paragraph_index"] = parent_row.get("paragraph_index")

    if extra:
        record.update(extra)

    return record


def merge_short_paragraph_runs(
    rows: List[Dict[str, Any]],
    short_threshold: int = 220,
    merged_max_chars: int = 1000,
) -> List[Dict[str, Any]]:
    """
    Gom các paragraph ngắn liên tiếp trong cùng section_path
    để tránh chunk quá vụn.
    Không đụng vào table, section_header, document_title.
    """
    merged: List[Dict[str, Any]] = []
    i = 0

    while i < len(rows):
        row = rows[i]
        block_type = row.get("block_type")
        raw_text = row.get("raw_text", "")

        if block_type != "paragraph" or not raw_text.strip():
            merged.append(row)
            i += 1
            continue

        current_group = [row]
        current_texts = [raw_text]
        current_len = safe_text_len(raw_text)

        j = i + 1
        while j < len(rows):
            nxt = rows[j]
            nxt_type = nxt.get("block_type")
            nxt_text = nxt.get("raw_text", "")

            if nxt_type != "paragraph":
                break
            if not nxt_text.strip():
                break
            if not same_section_path(row, nxt):
                break

            # Không gom nếu paragraph hiện tại là lead-in cho bullet list
            if is_leadin_text(current_texts[-1]) and is_bullet_text(nxt_text):
                break

            # Chỉ gom các đoạn ngắn
            if safe_text_len(nxt_text) > short_threshold:
                break

            candidate_len = safe_text_len("\n".join(current_texts + [nxt_text]))
            if candidate_len > merged_max_chars:
                break

            current_group.append(nxt)
            current_texts.append(nxt_text)
            current_len = candidate_len
            j += 1

        if len(current_group) == 1:
            merged.append(row)
        else:
            base = current_group[0].copy()
            base["raw_text"] = "\n".join(current_texts)
            base["merged_from_block_orders"] = [x.get("block_order") for x in current_group]
            base["block_type"] = "paragraph"
            merged.append(base)

        i = j if len(current_group) > 1 else i + 1

    return merged


def collect_leadin_and_bullets(
    rows: List[Dict[str, Any]],
    start_idx: int,
    max_chars: int,
) -> Tuple[Optional[str], int]:
    """
    Nếu rows[start_idx] là lead-in và các dòng sau là bullet cùng section_path,
    gom thành 1 chunk logic.
    Trả về (chunk_text, next_index).
    """
    row = rows[start_idx]
    raw_text = row.get("raw_text", "")
    if row.get("block_type") != "paragraph":
        return None, start_idx

    if not is_leadin_text(raw_text):
        return None, start_idx

    parts = [raw_text.strip()]
    section_path = row.get("section_path", [])
    j = start_idx + 1
    bullet_count = 0

    while j < len(rows):
        nxt = rows[j]
        nxt_type = nxt.get("block_type")
        nxt_text = nxt.get("raw_text", "")

        if nxt_type != "paragraph":
            break
        if not nxt_text.strip():
            break
        if (nxt.get("section_path") or []) != (section_path or []):
            break
        if not is_bullet_text(nxt_text):
            break

        candidate_text = "\n".join(parts + [nxt_text.strip()])
        if safe_text_len(candidate_text) > max_chars and bullet_count > 0:
            break

        parts.append(nxt_text.strip())
        bullet_count += 1
        j += 1

    if bullet_count == 0:
        return None, start_idx

    return "\n".join(parts).strip(), j


def chunk_rows(
    rows: List[Dict[str, Any]],
    paragraph_max_chars: int = 900,
    paragraph_overlap_sentences: int = 1,
    table_max_chars: int = 1200,
    emit_section_headers: bool = False,
    merge_short_paragraphs: bool = True,
    short_paragraph_threshold: int = 220,
    merged_paragraph_max_chars: int = 1000,
) -> List[Dict[str, Any]]:
    chunk_rows_out: List[Dict[str, Any]] = []

    working_rows = rows
    if merge_short_paragraphs:
        working_rows = merge_short_paragraph_runs(
            rows=rows,
            short_threshold=short_paragraph_threshold,
            merged_max_chars=merged_paragraph_max_chars,
        )

    i = 0
    while i < len(working_rows):
        row = working_rows[i]
        block_type = row.get("block_type")
        raw_text = row.get("raw_text", "")

        if block_type == "document_title":
            i += 1
            continue

        if block_type == "section_header":
            if emit_section_headers and raw_text.strip():
                chunk_rows_out.append(
                    build_chunk_record(
                        parent_row=row,
                        chunk_text=raw_text,
                        chunk_index_in_row=1,
                        total_chunks_in_row=1,
                        extra={"chunk_kind": "section_header"},
                    )
                )
            i += 1
            continue

        if block_type == "paragraph":
            if not raw_text.strip():
                i += 1
                continue

            # Ưu tiên gom lead-in + bullet list
            combined_text, next_i = collect_leadin_and_bullets(
                rows=working_rows,
                start_idx=i,
                max_chars=max(paragraph_max_chars, 1200),
            )
            if combined_text is not None:
                chunk_rows_out.append(
                    build_chunk_record(
                        parent_row=row,
                        chunk_text=combined_text,
                        chunk_index_in_row=1,
                        total_chunks_in_row=1,
                        extra={
                            "chunk_kind": "leadin_bullet_group",
                            "grouped_until_block_order": working_rows[next_i - 1].get("block_order"),
                        },
                    )
                )
                i = next_i
                continue

            # Nếu bản thân là bullet ngắn, giữ nguyên 1 chunk
            if is_bullet_text(raw_text) and safe_text_len(raw_text) <= paragraph_max_chars:
                chunk_rows_out.append(
                    build_chunk_record(
                        parent_row=row,
                        chunk_text=raw_text.strip(),
                        chunk_index_in_row=1,
                        total_chunks_in_row=1,
                        extra={"chunk_kind": "bullet"},
                    )
                )
                i += 1
                continue

            text_chunks = chunk_text_by_sentences(
                text=raw_text,
                max_chars=paragraph_max_chars,
                overlap_sentences=paragraph_overlap_sentences,
            )
            if not text_chunks:
                i += 1
                continue

            for idx, chunk_text in enumerate(text_chunks, start=1):
                chunk_rows_out.append(
                    build_chunk_record(
                        parent_row=row,
                        chunk_text=chunk_text,
                        chunk_index_in_row=idx,
                        total_chunks_in_row=len(text_chunks),
                        extra={"chunk_kind": "paragraph"},
                    )
                )
            i += 1
            continue

        if block_type == "table":
            table_rows = row.get("table_rows", [])
            table_chunks = chunk_table_rows(
                table_rows=table_rows,
                max_chars=table_max_chars,
            )

            if not table_chunks and raw_text.strip():
                table_chunks = [{
                    "text": raw_text,
                    "row_start": None,
                    "row_end": None,
                }]

            for idx, chunk_info in enumerate(table_chunks, start=1):
                chunk_rows_out.append(
                    build_chunk_record(
                        parent_row=row,
                        chunk_text=chunk_info["text"],
                        chunk_index_in_row=idx,
                        total_chunks_in_row=len(table_chunks),
                        extra={
                            "chunk_kind": "table",
                            "table_row_start": chunk_info.get("row_start"),
                            "table_row_end": chunk_info.get("row_end"),
                        },
                    )
                )
            i += 1
            continue

        if raw_text.strip():
            chunk_rows_out.append(
                build_chunk_record(
                    parent_row=row,
                    chunk_text=raw_text,
                    chunk_index_in_row=1,
                    total_chunks_in_row=1,
                    extra={"chunk_kind": "fallback"},
                )
            )

        i += 1

    return chunk_rows_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đọc JSONL block-level và xuất JSONL chunk-level để embed/index."
    )
    parser.add_argument("--input", required=False, help="Đường dẫn file JSONL block-level đầu vào")
    parser.add_argument("--output", required=False, help="Đường dẫn file JSONL chunk-level đầu ra")
    parser.add_argument("--paragraph-max-chars", type=int, default=900, help="Độ dài tối đa cho chunk paragraph")
    parser.add_argument("--paragraph-overlap-sentences", type=int, default=1, help="Số câu overlap giữa các chunk paragraph")
    parser.add_argument("--table-max-chars", type=int, default=1200, help="Độ dài tối đa cho chunk table")
    parser.add_argument(
        "--emit-section-headers",
        action="store_true",
        help="Xuất cả section_header thành chunk riêng",
    )
    parser.add_argument(
        "--no-merge-short-paragraphs",
        action="store_true",
        help="Tắt việc gom các paragraph ngắn liên tiếp",
    )
    parser.add_argument(
        "--short-paragraph-threshold",
        type=int,
        default=220,
        help="Ngưỡng ký tự để coi paragraph là ngắn",
    )
    parser.add_argument(
        "--merged-paragraph-max-chars",
        type=int,
        default=1000,
        help="Độ dài tối đa khi gom các paragraph ngắn",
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
            title="Chọn file JSONL block-level để chunk",
            filetypes=[("JSONL Files", "*.jsonl"), ("All Files", "*.*")],
        )

        if not input_file:
            print("Bạn chưa chọn file nào. Kết thúc chương trình.")
            return

    input_path = Path(input_file)

    if not output_file:
        output_path = input_path.with_name(input_path.stem + ".chunks.jsonl")
    else:
        output_path = Path(output_file)

    print(f"Đang đọc file: {input_path}...")
    rows = read_jsonl(input_path)

    print("Đang chunk dữ liệu...")
    chunks = chunk_rows(
        rows=rows,
        paragraph_max_chars=args.paragraph_max_chars,
        paragraph_overlap_sentences=args.paragraph_overlap_sentences,
        table_max_chars=args.table_max_chars,
        emit_section_headers=args.emit_section_headers,
        merge_short_paragraphs=not args.no_merge_short_paragraphs,
        short_paragraph_threshold=args.short_paragraph_threshold,
        merged_paragraph_max_chars=args.merged_paragraph_max_chars,
    )

    write_jsonl(output_path, chunks)
    print(f"[OK] Wrote {len(chunks)} chunks to {output_path}")


if __name__ == "__main__":
    main()