import os
import json
import pickle
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from google import genai
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables with explicit path
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
EMBEDDING_MODEL = "gemini-embedding-2-preview"

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_pickle(path: Path, data: Any):
    with path.open("wb") as f:
        pickle.dump(data, f)

def write_json(path: Path, data: Any):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def prepare_records(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records = []
    for i, row in enumerate(rows):
        record = row.copy()
        record["faiss_id"] = i
        # Use search_text if available, else text
        if "search_text" not in record:
            record["search_text"] = record.get("text", "")
        records.append(record)
    return records

def get_embeddings_gemini(texts: List[str], model: str, api_key: str) -> np.ndarray:
    client = genai.Client(api_key=api_key)
    
    embeddings = []
    batch_size = 5
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Creating Gemini embeddings"):
        batch = texts[i : i + batch_size]
        max_retries = 15
        for attempt in range(max_retries):
            try:
                result = client.models.embed_content(
                    model=model,
                    contents=batch,
                    config={
                        "task_type": "RETRIEVAL_DOCUMENT",
                    }
                )
                # result.embeddings is a list of Embedding objects, each has a 'values' attribute
                embeddings.extend([e.values for e in result.embeddings])
                time.sleep(5.0) # Aggressive throttling
                break
            except Exception as e:
                print(f"\n[!] Gemini API Error: {e}. Retrying {attempt+1}/{max_retries}...")
                time.sleep(5)
        else:
            raise RuntimeError(f"Gemini API Error after {max_retries} attempts.")
            
    return np.array(embeddings, dtype=np.float32)

def build_faiss_index(vectors: np.ndarray):
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index

def select_input_file() -> str:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return filedialog.askopenfilename(title="Select .chunks.jsonl file", filetypes=[("JSONL files", "*.jsonl")])

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read .chunks.jsonl, create Gemini embeddings and build FAISS local index."
    )
    parser.add_argument("--input", required=False, help="Path to .chunks.jsonl file")
    parser.add_argument("--output-dir", required=False, help="Directory to save FAISS index")
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="Gemini Embedding model name")
    parser.add_argument("--api-key", help="Gemini API Key")
    args = parser.parse_args()

    api_key = args.api_key or GEMINI_API_KEY
    if not api_key:
        print("ERROR: GEMINI_API_KEY missing. Please set environment variable or use --api-key.")
        return

    input_file = args.input
    if not input_file:
        input_file = select_input_file()
        if not input_file:
            print("No file selected. Exiting.")
            return

    input_path = Path(input_file)
    output_dir = args.output_dir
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

    print(f"Creating Gemini embeddings using model {args.model}...")
    vectors = get_embeddings_gemini(texts, args.model, api_key)

    # Normalize vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    print("Building FAISS index...")
    index = build_faiss_index(vectors=vectors)

    faiss_index_path = output_path / "index.faiss"
    metadata_path = output_path / "metadata.pkl"
    config_path = output_path / "config.json"

    # Workaround for Unicode paths on Windows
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
            "retrieval_type": "gemini_embeddings",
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
