"""Стенд сервиса поддержки «Фильмоскоп»: зависимости, которые можно ломать.

В бою эти два компонента живут на других машинах: внешний провайдер LLM
и векторная база. Здесь провайдер заменён заглушкой, а Qdrant поднят в
локальном режиме, без докера и сервера.

У каждой зависимости есть поле state — переключатель отказа:
"ok" — работает, "down" — соединение не устанавливается,
"slow" — соединение есть, ответа в отведённый таймаут нет.
"""

import json
import time
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


class DependencyError(RuntimeError):
    """Зависимость недоступна: аналог сетевой ошибки в бою."""


def load_articles(path: str = "kb_articles.json") -> list[dict]:
    """Читает статьи базы знаний из файла рядом со скриптом."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class LLMProvider:
    """Заглушка внешнего провайдера LLM с переключателем отказа.

    latency — время нормального ответа в секундах,
    calls — счётчик обращений, по нему видно нагрузку на провайдера.
    """

    def __init__(self, latency: float = 0.3):
        self.state = "ok"
        self.latency = latency
        self.calls = 0

    def ping(self, timeout: float = 1.0) -> bool:
        """Дешёвый служебный запрос: отвечает ли провайдер."""
        self._call(timeout, work=0.05)
        return True

    def complete(self, question: str, chunks: list[dict],
                 timeout: float = 1.0) -> str:
        """Возвращает ответ по найденным статьям.

        Живой провайдер сгенерировал бы текст по промпту. Заглушка берёт
        готовую формулировку из первой найденной статьи: уроку важно не
        качество ответа, а то, доходит ли запрос до провайдера.
        """
        self._call(timeout, work=self.latency)
        top = chunks[0]
        return f"{top['answer']} Источник: {top['doc_id']}."

    def _call(self, timeout: float, work: float) -> None:
        """Изображает сетевой вызов с учётом текущего состояния."""
        self.calls += 1
        if self.state == "down":
            raise DependencyError("llm: соединение отклонено")
        if self.state == "slow":
            time.sleep(timeout)
            raise TimeoutError(f"llm: нет ответа за {timeout} с")
        time.sleep(work)


class VectorStore:
    """Векторная база Qdrant в локальном режиме, с тем же переключателем."""

    def __init__(self, articles: list[dict], model_name: str = EMBEDDING_MODEL):
        self.state = "ok"
        self.articles = articles
        self.model = SentenceTransformer(model_name)
        self.client = QdrantClient(":memory:")
        passages = [f"passage: {a['title']}. {a['text']}" for a in articles]
        vectors = self.model.encode(passages, normalize_embeddings=True)
        self.client.create_collection(
            "kb",
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        self.client.upsert("kb", points=[
            models.PointStruct(id=i, vector=vector.tolist(), payload=article)
            for i, (vector, article) in enumerate(zip(vectors, articles))
        ])

    def ping(self, timeout: float = 1.0) -> bool:
        """Дешёвый служебный запрос: отвечает ли база."""
        self._check_state(timeout)
        self.client.get_collections()
        return True

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Ищет статьи по смыслу запроса, возвращает их вместе со score."""
        self._check_state(timeout=1.0)
        vector = self.model.encode(f"query: {query}", normalize_embeddings=True)
        found = self.client.query_points("kb", query=vector.tolist(),
                                         limit=top_k)
        return [dict(point.payload, score=round(point.score, 3))
                for point in found.points]

    def _check_state(self, timeout: float) -> None:
        """Проверяет переключатель отказа перед обращением к базе."""
        if self.state == "down":
            raise DependencyError("vectorstore: соединение отклонено")
        if self.state == "slow":
            time.sleep(timeout)
            raise TimeoutError(f"vectorstore: нет ответа за {timeout} с")
