"""Стенд оценки: сервис поддержки «Фильмоскоп» и его прогон по набору.

Поиск здесь настоящий: Qdrant в локальном режиме и та же модель
эмбеддингов, что во всей теме. Ответы модели и вызовы инструментов
записаны заранее — настоящий провайдер в уроке не поднимается, а
evaluation-пайплайн вокруг него от этого не меняется ни строкой.
"""

import json
import re
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def load_dataset(path: str = "eval_dataset.json") -> dict:
    """Читает справочник, тестовый набор и записанный прогон ассистента."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_sentences(text: str) -> list[str]:
    """Делит текст на предложения по точке, вопросу и восклицанию."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part for part in parts if len(part) > 10]


class Assistant:
    """Сервис поддержки: настоящий поиск по справочнику плюс записанные ответы.

    Метод search() выполняет настоящий поиск по смыслу, run() добавляет к
    найденному ответ ассистента и список вызванных инструментов из записи
    прогона.
    """

    def __init__(self, data: dict, model_name: str = EMBEDDING_MODEL):
        self.articles = data["articles"]
        self.recorded = {item["qid"]: item for item in data["run"]}
        self.model = SentenceTransformer(model_name)
        passages = [f"passage: {a['title']}. {a['text']}"
                    for a in self.articles]
        vectors = self.model.encode(passages, normalize_embeddings=True)
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "kb",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self.client.upsert("kb", points=[
            models.PointStruct(id=i, vector=vector.tolist(), payload=article)
            for i, (vector, article) in enumerate(zip(vectors, self.articles))
        ])

    def embed_queries(self, texts: list[str]):
        """Кодирует тексты как запросы: префикс query: модели e5."""
        return self.model.encode([f"query: {t}" for t in texts],
                                 normalize_embeddings=True)

    def embed_passages(self, texts: list[str]):
        """Кодирует тексты как фрагменты базы: префикс passage: модели e5."""
        return self.model.encode([f"passage: {t}" for t in texts],
                                 normalize_embeddings=True)

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        """Ищет статьи по смыслу запроса, возвращает их вместе со score."""
        vector = self.embed_queries([question])[0]
        found = self.client.query_points("kb", query=vector.tolist(),
                                         limit=top_k)
        return [dict(point.payload, score=round(point.score, 3))
                for point in found.points]

    def run(self, case: dict, top_k: int = 5) -> dict:
        """Прогоняет один кейс через поиск, генерацию и агента."""
        found = self.search(case["question"], top_k=top_k)
        recorded = self.recorded[case["qid"]]
        return {
            "qid": case["qid"],
            "question": case["question"],
            "found": found,
            "answer": recorded["answer"],
            "tool_calls": recorded["tool_calls"],
        }
