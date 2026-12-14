"""Zero-dependency semantic vector embedder using Gemini (or custom callable for tests)."""

import json
import math
import os
from pathlib import Path
from typing import Callable, List, Optional
import urllib.error
import urllib.request


def _load_dotenv(path: str = ".env") -> None:
    env_file = Path(path)
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def normalize(vec: List[float]) -> List[float]:
    """L2-normalize a vector so dot product equals cosine similarity."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return list(vec)
    return [x / norm for x in vec]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Return cosine similarity in [-1.0, 1.0] between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class BaseEmbedder:
    def embed(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]


class GeminiEmbedder(BaseEmbedder):
    """Calls Gemini's free-tier gemini-embedding-001 endpoint for 256-dim vectors."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-embedding-001",
        dimensions: int = 256,
    ):
        _load_dotenv()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GeminiEmbedder requires GEMINI_API_KEY in env or .env.")
        self.model = model
        self.dimensions = dimensions

    def embed(self, text: str) -> List[float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:embedContent?key={self.api_key}"
        )
        payload = {
            "content": {"parts": [{"text": text}]},
            "taskType": "SEMANTIC_SIMILARITY",
            "outputDimensionality": self.dimensions,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Embedding HTTP {exc.code}: {body}") from exc
        values = raw.get("embedding", {}).get("values") or []
        return normalize([float(x) for x in values])

    def embed_batch(self, texts: List[str], chunk_size: int = 100) -> List[List[float]]:
        """Batch-embeds texts via Gemini batchEmbedContents (up to 100 per HTTP call)."""
        if not texts:
            return []
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:batchEmbedContents?key={self.api_key}"
        )
        results: List[List[float]] = []
        for i in range(0, len(texts), chunk_size):
            chunk = texts[i : i + chunk_size]
            requests_payload = [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "outputDimensionality": self.dimensions,
                }
                for t in chunk
            ]
            req = urllib.request.Request(
                url,
                data=json.dumps({"requests": requests_payload}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Batch embedding HTTP {exc.code}: {body}") from exc
            for item in raw.get("embeddings", []):
                vals = item.get("values") or []
                results.append(normalize([float(x) for x in vals]))
        return results


class MiniLMEmbedder(BaseEmbedder):
    """Local offline semantic embedder (all-MiniLM-L6-v2 via fastembed, 384-dim)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is required for MiniLMEmbedder. Install with: pip install fastembed"
            ) from exc
        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> List[float]:
        return normalize([float(x) for x in next(self.model.embed([text]))])

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [normalize([float(x) for x in v]) for v in self.model.embed(texts)]


class CallableEmbedder(BaseEmbedder):
    """Wraps a custom embedding function for offline tests."""

    def __init__(self, fn: Callable[[str], List[float]]):
        self.fn = fn

    def embed(self, text: str) -> List[float]:
        return normalize(self.fn(text))


class RunningMeanCenterer:
    """Online running-mean centerer (v - μ) to remove embedding anisotropy."""

    def __init__(self, warmup: int = 8):
        self.warmup = warmup
        self.count = 0
        self.mean: List[float] = []

    def center(self, vector: List[float], update: bool = True) -> List[float]:
        """Subtracts running mean after warmup and re-normalizes."""
        if not vector:
            return []
        if not self.mean:
            self.mean = [0.0] * len(vector)
        if update:
            self.count += 1
            alpha = 1.0 / self.count
            self.mean = [m + alpha * (x - m) for m, x in zip(self.mean, vector)]
        if self.count < self.warmup:
            return normalize(vector)
        centered = [x - m for x, m in zip(vector, self.mean)]
        if sum(x * x for x in centered) < 1e-8:
            return normalize(vector)
        return normalize(centered)

