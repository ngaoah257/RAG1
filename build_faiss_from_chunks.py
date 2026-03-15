import os
import json
import pickle
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
from voyage_lite import VoyageLite as VoyageClient
from tqdm import tqdm
from dotenv import load_dotenv
import collections

# Load môi trường từ file .env
load_dotenv()

# Cấu hình Voyage AI API
API_KEY = os.environ.get("VOYAGE_API_KEY")
EMBEDDING_MODEL = "voyage-context-3"
DEFAULT_DIMENSION = 1024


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
        root_section = section_path[0] if section_path else None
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
            "root_section": row.get("root_section"),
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


def get_embeddings_contextualized(records: List[Dict[str, Any]], model: str) -> np.ndarray:
    """Gọi Voyage AI API để lấy contextualized embeddings bằng cách nhóm theo document."""
    if not API_KEY:
        raise ValueError("Thiếu VOYAGE_API_KEY trong môi trường.")
    
    vo = VoyageClient(api_key=API_KEY)
    
    # Nhóm records theo source_file
    doc_groups = collections.defaultdict(list)
    for r in records:
        doc_groups[r["source_file"]].append(r)
    
    # Map để giữ đúng thứ tự ban đầu sau khi nhóm
    id_to_vector = {}
    
    for source_file, group_records in tqdm(doc_groups.items(), desc="Creating contextualized embeddings"):
        texts = [r["search_text"] for r in group_records]
        
        # Voyage contextualized_embed accepts List[List[str]] for multiple docs,
        # but here we call per doc for better control.
        
        max_retries = 5
        for attempt in range(max_retries):
            try:
                result = vo.contextualized_embed(
                    inputs=[texts],
                    model=model,
                    input_type="document"
                )
                # result.results[0].embeddings is List[List[float]]
                doc_embeddings = result.results[0].embeddings
                
                for r, vec in zip(group_records, doc_embeddings):
                    id_to_vector[r["faiss_id"]] = vec
                
                time.sleep(0.5) # Slight throttling
                break
            except Exception as e:
                print(f"\n[!] Voyage AI Error: {e}. Retrying {attempt+1}/{max_retries}...")
                time.sleep(5)
        else:
            raise RuntimeError(f"Voyage AI Error after {max_retries} attempts.")

    # Sắp xếp lại theo faiss_id ban đầu
    vectors = [id_to_vector[i] for i in range(len(records))]
    return np.array(vectors).astype(np.float32)


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    if vectors.ndim != 2:
        raise ValueError("Vectors phải là ma trận 2 chiều [n, dim].")

    dim = vectors.shape[1]
    # Gemini embeddings thường đã chuẩn hóa (normalized), 
    # dùng Inner Product (IP) cho độ tương đồng Cosine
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
        description="Read .chunks.jsonl, create Voyage AI embeddings and build FAISS local index."
    )
    parser.add_argument("--input", required=False, help="Đường dẫn file .chunks.jsonl đầu vào")
    parser.add_argument("--output-dir", required=False, help="Thư mục lưu index FAISS")
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="Voyage AI model name")
    parser.add_argument("--api-key", help="Voyage AI API Key (if not in environment)")
    args = parser.parse_args()

    api_key = args.api_key or API_KEY
    if not api_key:
        print("ERROR: VOYAGE_API_KEY missing. Please set environment variable or use --api-key.")
        return

    input_file = args.input
    output_dir = args.output_dir

    if not input_file:
        input_file = select_input_file()
        if not input_file:
            print("No file selected. Exiting.")
            return

    input_path = Path(input_file)

    if not output_dir:
        output_path = input_path.with_name(input_path.stem + "_faiss_gemini")
    else:
        output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Reading file: {input_path}...")
    rows = read_jsonl(input_path)
    records = prepare_records(rows)

    if not records:
        print("No valid chunks found to build index.")
        return

    texts = [r["search_text"] for r in records]

    print(f"Creating Voyage AI contextualized embeddings using model {args.model}...")
    vectors = get_embeddings_contextualized(records, args.model)

    # Chuẩn hóa nếu cần (thường genai đã chuẩn hóa, nhưng đảm bảo an toàn)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    print("Building FAISS index...")
    index = build_faiss_index(vectors=vectors)

    faiss_index_path = output_path / "index.faiss"
    metadata_path = output_path / "metadata.pkl"
    config_path = output_path / "config.json"

    # Workaround cho lỗi Unicode path trên Windows với faiss.write_index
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
            "retrieval_type": "voyage_contextualized_embeddings",
            "model_name": args.model,
            "num_vectors": int(vectors.shape[0]),
            "embedding_dim": int(vectors.shape[1]),
            "indexed_field": "search_text",
            "files": {
                "faiss_index": "index.faiss",
                "metadata": "metadata.pkl",
            },
        },
    )

    print(f"[OK] FAISS index saved to: {faiss_index_path}")
    print(f"[OK] Metadata saved to: {metadata_path}")
    print(f"[OK] Num vectors: {vectors.shape[0]}, dimension: {vectors.shape[1]}")


if __name__ == "__main__":
    main()