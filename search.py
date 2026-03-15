import sys
import os
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

import numpy as np
import faiss
from dotenv import load_dotenv
import shutil
from voyage_lite import VoyageLite as VoyageClient
from google import genai

# Global variable for local KaLM model to avoid re-loading
_KALM_MODEL = None

# Hỗ trợ hiển thị tiếng Việt trên Windows terminal
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Load môi trường từ file .env với đường dẫn tuyệt đối
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

VOYAGE_API_KEY = os.environ.get("VOYAGE_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
VOYAGE_MODEL = "voyage-3"
GEMINI_MODEL = "gemini-embedding-2-preview"


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_bundle(index_dir: Path):
    config_path = index_dir / "config.json"
    index_path = index_dir / "index.faiss"
    metadata_path = index_dir / "metadata.pkl"

    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {config_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {index_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {metadata_path}")

    config = read_json(config_path)
    # Workaround cho lỗi Unicode path trên Windows với faiss.read_index
    temp_index_path = index_dir / "temp_read_index.faiss"
    shutil.copy2(index_path, temp_index_path)
    try:
        index = faiss.read_index(str(temp_index_path))
    finally:
        if temp_index_path.exists():
            temp_index_path.unlink()
    metadata = read_pickle(metadata_path)

    vectorizer = None
    vectorizer_path = index_dir / "vectorizer.pkl"
    if vectorizer_path.exists():
        vectorizer = read_pickle(vectorizer_path)

    return config, index, metadata, vectorizer


def normalize_text(s: str) -> str:
    return " ".join((s or "").lower().split())


def embed_query_tfidf(vectorizer, query: str) -> np.ndarray:
    X = vectorizer.transform([query]).astype(np.float32).toarray()
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def embed_query_voyage(query: str, model_name: str, api_key: str) -> np.ndarray:
    """
    Gọi Voyage AI API để lấy embedding cho câu hỏi.
    """
    vo = VoyageClient(api_key=api_key)
    
    # Với query, ta dùng client.embed và input_type="query"
    result = vo.embed(
        texts=[query],
        model=model_name,
        input_type="query"
    )
    
    vector = np.array(result.embeddings[0], dtype=np.float32)
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)

    # Thường Voyage đã normalize, nhưng đảm bảo nhất quán
    norms = np.linalg.norm(vector, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vector / norms


def embed_query_gemini(query: str, model_name: str, api_key: str) -> np.ndarray:
    """
    Gọi Gemini API để lấy embedding cho câu hỏi.
    """
    client = genai.Client(api_key=api_key)
    result = client.models.embed_content(
        model=model_name,
        contents=query,
        config={
            "task_type": "RETRIEVAL_QUERY",
        }
    )
    vector = np.array(result.embeddings[0].values, dtype=np.float32)
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)

    norms = np.linalg.norm(vector, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vector / norms


def embed_query_kalm(query: str, model_name: str, config: Dict[str, Any]) -> np.ndarray:
    """
    Gọi model KaLM local qua sentence-transformers.
    """
    global _KALM_MODEL
    from sentence_transformers import SentenceTransformer
    
    if _KALM_MODEL is None:
        print(f"Loading local model: {model_name}...")
        _KALM_MODEL = SentenceTransformer(model_name, trust_remote_code=True)
        _KALM_MODEL.max_seq_length = config.get("max_seq_length", 2048)
    
    instruction = config.get("query_instruction", "Instruct: Given a query, retrieve documents that answer the query.\nQuery: ")
    
    vector = _KALM_MODEL.encode(
        [query],
        prompt=instruction,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)
    return vector


def extract_best_root_matches(query: str, metadata: List[Dict[str, Any]]) -> List[str]:
    q = normalize_text(query)
    roots = []
    seen = set()

    for item in metadata:
        root = item.get("root_section")
        if not root:
            continue
        nr = normalize_text(root)
        if nr and nr in q and nr not in seen:
            roots.append(root)
            seen.add(nr)

    return roots


def get_query_section_keywords(query: str) -> List[str]:
    """
    Trích các cụm section hay gặp trong query để boost theo section_path.
    """
    q = normalize_text(query)

    candidates = [
        "chẩn đoán xác định",
        "chẩn đoán nguyên nhân",
        "cận lâm sàng",
        "lâm sàng",
        "điều trị",
        "đại cương",
        "chẩn đoán",
    ]

    matched = [kw for kw in candidates if kw in q]
    matched.sort(key=len, reverse=True)
    return matched


def compute_section_boost(section_path: List[str], matched_keywords: List[str]) -> float:
    """
    Cộng điểm nếu section_path khớp các keyword quan trọng trong query.
    """
    if not section_path or not matched_keywords:
        return 0.0

    joined = normalize_text(" > ".join(section_path))
    boost = 0.0

    for kw in matched_keywords:
        if kw in joined:
            if kw == "chẩn đoán xác định":
                boost += 0.20
            elif kw in {"cận lâm sàng", "lâm sàng"}:
                boost += 0.12
            elif kw in {"chẩn đoán", "điều trị", "đại cương", "chẩn đoán nguyên nhân"}:
                boost += 0.08

    return boost


def can_merge_items(current: Dict[str, Any], next_item: Dict[str, Any]) -> bool:
    """
    Điều kiện hợp nhất an toàn hơn:
    - cùng root_section
    - cùng section_path
    - block gần nhau
    - không merge table với paragraph
    """
    same_root = current.get("root_section") == next_item.get("root_section")
    same_path = current.get("section_path") == next_item.get("section_path")
    same_kind = current.get("chunk_kind") == next_item.get("chunk_kind")

    current_order = current.get("parent_block_order", 0) or 0
    next_order = next_item.get("parent_block_order", 0) or 0
    near_block = abs(next_order - current_order) <= 1

    if not same_root or not same_path or not near_block:
        return False

    # paragraph/bullet/leadin_bullet_group có thể merge, table thì không
    mergeable_kinds = {"paragraph", "bullet", "leadin_bullet_group"}
    if current.get("chunk_kind") not in mergeable_kinds:
        return False
    if next_item.get("chunk_kind") not in mergeable_kinds:
        return False

    return True


def merge_text_no_duplicate(current_text: str, next_text: str) -> str:
    """
    Nối text nhưng tránh lặp toàn phần.
    """
    a = (current_text or "").strip()
    b = (next_text or "").strip()

    if not a:
        return b
    if not b:
        return a
    if b in a:
        return a
    if a in b:
        return b

    return a + "\n" + b


def group_and_merge_results(
    raw_results: List[Tuple[float, int]],
    metadata: List[Dict[str, Any]],
    query: str,
    root_boost: float = 0.20,
) -> List[Dict[str, Any]]:
    matched_roots = extract_best_root_matches(query, metadata)
    matched_section_keywords = get_query_section_keywords(query)

    grouped_data = defaultdict(list)

    for base_score, idx in raw_results:
        if idx < 0 or idx >= len(metadata):
            continue

        item = metadata[idx].copy()
        score = float(base_score)

        root = item.get("root_section", "Khác")
        if root in matched_roots:
            score += root_boost

        score += compute_section_boost(
            section_path=item.get("section_path", []),
            matched_keywords=matched_section_keywords,
        )

        item["score"] = score
        item["base_score"] = float(base_score)
        grouped_data[root].append(item)

    final_results = []

    for _, items in grouped_data.items():
        items.sort(
            key=lambda x: (
                x.get("section_path", []),
                x.get("parent_block_order", 0),
                x.get("chunk_index_in_block", 0),
            )
        )

        merged_items = []
        if not items:
            continue

        current = items[0]
        for next_item in items[1:]:
            if can_merge_items(current, next_item):
                current["text"] = merge_text_no_duplicate(
                    current.get("text", ""),
                    next_item.get("text", ""),
                )
                current["score"] = max(current["score"], next_item["score"])
                current["base_score"] = max(current["base_score"], next_item["base_score"])
            else:
                merged_items.append(current)
                current = next_item

        merged_items.append(current)
        final_results.extend(merged_items)

    final_results.sort(key=lambda x: x["score"], reverse=True)

    for rank, item in enumerate(final_results, start=1):
        item["rank"] = rank

    return final_results


def search_index(
    index,
    metadata: List[Dict[str, Any]],
    query_vector: np.ndarray,
    query: str,
    top_k: int = 5,
    fetch_k: int = 20,
    root_boost: float = 0.20,
) -> List[Dict[str, Any]]:
    scores, indices = index.search(query_vector, fetch_k)
    raw_results = list(zip(scores[0], indices[0]))

    processed_results = group_and_merge_results(
        raw_results=raw_results,
        metadata=metadata,
        query=query,
        root_boost=root_boost,
    )

    return processed_results[:top_k]


def format_result(result: Dict[str, Any]) -> str:
    section_path = " > ".join(result.get("section_path", []))
    lines = [
        f"[{result.get('rank')}] score={result.get('score'):.4f} | base_score={result.get('base_score'):.4f}",
        f"doc_title: {result.get('doc_title')}",
        f"root_section: {result.get('root_section')}",
        f"Path: {section_path}",
        f"File: {result.get('source_file')}",
        f"Nội dung:",
        f"{result.get('text')}",
    ]
    return "\n".join(lines)


def select_index_dir() -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    selected = filedialog.askdirectory(title="Chọn thư mục FAISS index")
    return selected or None


def interactive_search(index, metadata, config, vectorizer, top_k: int, root_boost: float, api_key: Optional[str]) -> None:
    retrieval_type = config.get("retrieval_type", "tfidf_faiss")
    model_name = config.get("model_name", GEMINI_MODEL)

    print(f"Search mode: {retrieval_type}")
    if "voyage" in retrieval_type:
        print(f"Using model: {model_name}")

    print("Enter your query to search. Type 'exit' to quit.")
    while True:
        query = input("\nCâu hỏi: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Finished.")
            return

        if "voyage" in retrieval_type:
            if not api_key:
                print("ERROR: Voyage API key missing.")
                return
            qv = embed_query_voyage(query, model_name, api_key)
        elif "gemini" in retrieval_type:
            if not api_key:
                print("ERROR: Gemini API key missing.")
                return
            qv = embed_query_gemini(query, model_name, api_key)
        elif "kalm" in retrieval_type:
            qv = embed_query_kalm(query, model_name, config)
        else:
            if vectorizer is None:
                print("ERROR: TF-IDF vectorizer not found.")
                return
            qv = embed_query_tfidf(vectorizer, query)

        results = search_index(
            index=index,
            metadata=metadata,
            query_vector=qv,
            query=query,
            top_k=top_k,
            root_boost=root_boost,
        )

        if not results:
            print("No results found.")
            continue

        print("\n" + "=" * 40 + " SEARCH RESULTS " + "=" * 40)
        for result in results:
            print(format_result(result))
            print("-" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search on FAISS index (Voyage AI).")
    parser.add_argument("--index-dir", required=False, help="Thư mục chứa index")
    parser.add_argument("--query", required=False, help="Câu hỏi cần tìm kiếm")
    parser.add_argument("--top-k", type=int, default=5, help="Num of results to return")
    parser.add_argument("--fetch-k", type=int, default=20, help="Num of raw results from FAISS before rerank")
    parser.add_argument("--root-boost", type=float, default=0.20, help="Boost score for root_section match")
    parser.add_argument("--api-key", help="Voyage AI API Key, or use VOYAGE_API_KEY environment variable")
    args = parser.parse_args()

    index_dir_arg = args.index_dir
    if not index_dir_arg:
        index_dir_arg = select_index_dir()
        if not index_dir_arg:
            print("No index directory selected. Exiting.")
            return

    index_dir = Path(index_dir_arg)
    print(f"Loading index from: {index_dir} ...")
    config, index, metadata, vectorizer = load_bundle(index_dir)

    retrieval_type = config.get("retrieval_type", "tfidf_faiss")
    
    # Lấy API key tương ứng
    api_key = args.api_key
    if not api_key:
        if "voyage" in retrieval_type:
            api_key = VOYAGE_API_KEY
        elif "gemini" in retrieval_type:
            api_key = GEMINI_API_KEY
    
    model_name = config.get("model_name", GEMINI_MODEL)

    if args.query:
        if "voyage" in retrieval_type:
            if not api_key:
                print("ERROR: Voyage API key missing.")
                return
            qv = embed_query_voyage(args.query, model_name, api_key)
        elif "gemini" in retrieval_type:
            if not api_key:
                print("ERROR: Gemini API key missing.")
                return
            qv = embed_query_gemini(args.query, model_name, api_key)
        elif "kalm" in retrieval_type:
            qv = embed_query_kalm(args.query, model_name, config)
        else:
            if vectorizer is None:
                print("LỖI: Index TF-IDF nhưng không tìm thấy vectorizer.pkl")
                return
            qv = embed_query_tfidf(vectorizer, args.query)

        results = search_index(
            index=index,
            metadata=metadata,
            query_vector=qv,
            query=args.query,
            top_k=args.top_k,
            fetch_k=args.fetch_k,
            root_boost=args.root_boost,
        )

        for result in results:
            print(format_result(result))
            print("-" * 80)
        return

    interactive_search(
        index=index,
        metadata=metadata,
        config=config,
        vectorizer=vectorizer,
        top_k=args.top_k,
        root_boost=args.root_boost,
        api_key=api_key,
    )


if __name__ == "__main__":
    main()