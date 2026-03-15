import sys
import os
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
from tqdm import tqdm
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

# Hỗ trợ hiển thị tiếng Việt trên Windows terminal
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Load môi trường từ file .env
load_dotenv()

EMBEDDING_MODEL = "HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v2"
DEFAULT_MAX_SEQ_LENGTH = 2048
DEFAULT_BATCH_SIZE = 32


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


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_pickle(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f)


def build_search_text(section_path: List[str], text: str) -> str:
    prefix = " > ".join([x for x in section_path if isinstance(x, str) and x.strip()])
    if prefix:
        return f"{prefix}\n{text}"
    return text


def prepare_records(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in rows:
        text = row.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue

        section_path = row.get("section_path", []) or []
        root_section = row.get("root_section") or (section_path[0] if section_path else None)
        search_text = build_search_text(section_path, text)

        record = {
            "faiss_id": len(records),
            "id": row.get("id"),
            "doc_id": row.get("doc_id"),
            "doc_title": row.get("doc_id") or row.get("doc_title"),
            "source_file": row.get("source_file"),
            "root_section": root_section,
            "parent_block_id": row.get("parent_block_id"),
            "parent_block_type": row.get("parent_block_type"),
            "parent_block_order": row.get("parent_block_order"),
            "section_path": section_path,
            "leaf_section": row.get("leaf_section"),
            "source_kind": row.get("source_kind"),
            "heading_level": row.get("heading_level"),
            "table_index": row.get("table_index"),
            "paragraph_index": row.get("paragraph_index"),
            "chunk_index_in_block": row.get("chunk_index_in_block"),
            "chunk_count_in_block": row.get("chunk_count_in_block"),
            "chunk_kind": row.get("chunk_kind"),
            "table_row_start": row.get("table_row_start"),
            "table_row_end": row.get("table_row_end"),
            "text": text,
            "search_text": search_text,
        }
        records.append(record)
    return records


def get_kalm_model(model_name: str, max_seq_length: int) -> SentenceTransformer:
    """
    Load model KaLM local.
    """
    model = SentenceTransformer(
        model_name,
        trust_remote_code=True,
    )
    model.max_seq_length = max_seq_length
    return model


def get_document_embeddings(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """
    Embed document/passages.
    Theo model card, passages encode trực tiếp; query mới cần instruction.
    """
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    if vectors.ndim != 2:
        raise ValueError("Vectors phải là ma trận 2 chiều [n, dim].")

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def select_input_file() -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    input_file = filedialog.askopenfilename(
        title="Chọn file chunks JSONL để build FAISS",
        filetypes=[("JSONL Files", "*.jsonl"), ("All Files", "*.*")],
    )
    return input_file or None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đọc .chunks.jsonl, tạo embeddings bằng KaLM local và build FAISS."
    )
    parser.add_argument("--input", required=False, help="Đường dẫn file .chunks.jsonl đầu vào")
    parser.add_argument("--output-dir", required=False, help="Thư mục lưu index FAISS")
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="Tên model embedding local")
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH, help="Giới hạn token tối đa khi encode")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size khi encode")
    args = parser.parse_args()

    input_file = args.input
    output_dir = args.output_dir

    if not input_file:
        input_file = select_input_file()
        if not input_file:
            print("Bạn chưa chọn file nào. Kết thúc chương trình.")
            return

    input_path = Path(input_file)

    if not output_dir:
        output_path = input_path.with_name(input_path.stem + "_faiss_kalm")
    else:
        output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Đang đọc file: {input_path}...")
    rows = read_jsonl(input_path)
    records = prepare_records(rows)

    if not records:
        print("Không có chunk hợp lệ để build index.")
        return

    texts = [r["search_text"] for r in records]

    print(f"Đang nạp model local: {args.model} ...")
    model = get_kalm_model(args.model, args.max_seq_length)

    print("Đang tạo embeddings...")
    vectors = get_document_embeddings(
        model=model,
        texts=texts,
        batch_size=args.batch_size,
    )

    print("Đang build FAISS index...")
    index = build_faiss_index(vectors=vectors)

    faiss_index_path = output_path / "index.faiss"
    metadata_path = output_path / "metadata.pkl"
    config_path = output_path / "config.json"

    temp_index_path = output_path / "temp_index.faiss"
    faiss.write_index(index, str(temp_index_path))
    if faiss_index_path.exists():
        faiss_index_path.unlink()
    temp_index_path.rename(faiss_index_path)

    write_pickle(metadata_path, records)
    write_json(
        config_path,
        {
            "input_file": input_path.name,
            "retrieval_type": "kalm_local_embeddings",
            "model_name": args.model,
            "num_vectors": int(vectors.shape[0]),
            "embedding_dim": int(vectors.shape[1]),
            "indexed_field": "search_text",
            "max_seq_length": args.max_seq_length,
            "batch_size": args.batch_size,
            "files": {
                "faiss_index": "index.faiss",
                "metadata": "metadata.pkl",
            },
        },
    )

    print(f"[OK] Đã lưu FAISS index vào: {faiss_index_path}")
    print(f"[OK] Đã lưu metadata vào: {metadata_path}")
    print(f"[OK] Số vector: {vectors.shape[0]}, kích thước vector: {vectors.shape[1]}")


if __name__ == "__main__":
    main()