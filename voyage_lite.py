import os
import requests
import time
from typing import List, Dict, Any, Optional

class VoyageLiteClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.voyageai.com/v1"

    def embed(self, texts: List[str], model: str, input_type: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "input": texts,
            "model": model
        }
        if input_type:
            data["input_type"] = input_type

        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()

    def contextualized_embed(self, inputs: List[List[str]], model: str, input_type: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.base_url}/contextualizedembeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "inputs": inputs,
            "model": model
        }
        if input_type:
            data["input_type"] = input_type

        response = requests.post(url, headers=headers, json=data)
        if response.status_code != 200:
             print(f"DEBUG: Voyage Error Body: {response.text}")
        response.raise_for_status()
        return response.json()

# Helper for wrapping results like the original voyageai package if needed
class VoyageResponse:
    def __init__(self, data: Dict[str, Any], is_contextual: bool = False):
        if is_contextual:
            # Contextual response has .results which is list of ContextualizedEmbeddingsResult
            self.results = [ContextualizedResult(r) for r in data.get("data", [])]
        else:
            # Regular response has .embeddings
            self.embeddings = data.get("data", [])
            # Some versions use "data" as list of objects with "embedding" key
            if self.embeddings and isinstance(self.embeddings[0], dict):
                self.embeddings = [item["embedding"] for item in self.embeddings]

class ContextualizedResult:
    def __init__(self, data: Dict[str, Any]):
        # data is an item from the "data" list in Voyage response
        # Each item has an "embeddings" list (plural)
        self.embeddings = [e.get("embedding", []) for e in data.get("embeddings", [])]

class VoyageLite:
    def __init__(self, api_key: str):
        self.client = VoyageLiteClient(api_key)
    
    def embed(self, texts: List[str], model: str, input_type: Optional[str] = None):
        data = self.client.embed(texts, model, input_type)
        return VoyageResponse(data)
        
    def contextualized_embed(self, inputs: List[List[str]], model: str, input_type: Optional[str] = None):
        data = self.client.contextualized_embed(inputs, model, input_type)
        # Voyage contextualized API response structure:
        # { "data": [ { "embedding": [[...], [...]], "index": 0 } ], ... }
        return VoyageResponse(data, is_contextual=True)
