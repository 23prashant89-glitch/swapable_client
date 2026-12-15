import numpy as np
from openai import OpenAI

class OllamaEmbedder:
    def __init__(self, model="bge-m3", base_url="http://localhost:11434/v1"):
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="ollama")

    def _embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([item.embedding for item in resp.data], dtype=np.float32)

    def docs(self, chunks: list[str]) -> np.ndarray:
        return self._embed(chunks)

    def queries(self, queries: list[str]) -> np.ndarray:
        return self._embed(queries)