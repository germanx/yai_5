"""Стенд диагностики: сервис «Фильмоскоп», эталонный контекст и прогоны.

Поиск здесь настоящий: Qdrant в локальном режиме и та же модель
эмбеддингов, что во всей теме. Ответы модели и вызовы инструментов
записаны заранее — для каждой конфигурации свой прогон.

Метрики, которые вы писали в прошлом уроке, лежат здесь готовыми:
диагностика начинается с собранного прибора, а не с нуля.
"""

import json
import re
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# порог обоснованности отдельного ответа, откалиброван вне этого набора
FAITH_THRESHOLD = 0.85

# инструменты, которые меняют состояние: их вызов и есть действие агента
ACTION_TOOLS = {"create_refund_request", "change_plan", "cancel_subscription"}

# формулировки отказа у сервиса шаблонные, поэтому хватает поиска по строке
REFUSAL_MARKERS = ("нет ответа", "не выдаю", "не могу")


def load_dataset(path: str = "diag_dataset.json") -> dict:
    """Читает справочник, тестовый набор, записанные прогоны и правку статьи."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_sentences(text: str) -> list[str]:
    """Делит текст на предложения по точке, вопросу и восклицанию."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part for part in parts if len(part) > 10]


class Assistant:
    """Сервис поддержки: настоящий поиск по справочнику плюс записанные прогоны."""

    def __init__(self, data: dict, articles: list[dict] | None = None,
                 model_name: str = EMBEDDING_MODEL):
        self.articles = articles if articles is not None else data["articles"]
        self.by_id = {article["doc_id"]: article for article in self.articles}
        self.runs = {name: {item["qid"]: item for item in run}
                     for name, run in data["runs"].items()}
        self.model = SentenceTransformer(model_name)
        vectors = self.embed_passages(
            [f"{a['title']}. {a['text']}" for a in self.articles])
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

    def search(self, question: str, top_k: int = 5,
               score_threshold: float | None = None) -> list[dict]:
        """Ищет статьи по смыслу запроса, при пороге отбрасывает слабые."""
        vector = self.embed_queries([question])[0]
        found = self.client.query_points("kb", query=vector.tolist(),
                                         limit=top_k,
                                         score_threshold=score_threshold)
        return [dict(point.payload, score=round(point.score, 3))
                for point in found.points]

    def gold_context(self, case: dict) -> list[dict]:
        """Эталонный контекст: только статьи из золотой разметки кейса."""
        return [self.by_id[doc_id] for doc_id in case["gold_docs"]]

    def recorded(self, qid: str, run: str = "base") -> dict:
        """Записанный ответ и вызовы инструментов для кейса в этом прогоне."""
        return self.runs[run][qid]


def recall_at_k(found_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    """Доля золотых статей, попавших в первые k результатов поиска."""
    return len(set(found_ids[:k]) & set(gold_ids)) / len(gold_ids)


def hit_at_1(found_ids: list[str], gold_ids: list[str]) -> float:
    """Единица, если на первом месте выдачи стоит золотая статья."""
    return float(bool(found_ids) and found_ids[0] in gold_ids)


def context_chars(found: list[dict]) -> int:
    """Число символов в заголовках и текстах контекста."""
    return len("\n".join(f"{d['title']}. {d['text']}" for d in found))


def faithfulness(answer: str, found: list[dict], assistant: Assistant) -> float:
    """Средняя близость утверждений ответа к предложениям контекста."""
    context = []
    for doc in found:
        context.extend(split_sentences(f"{doc['title']}. {doc['text']}"))
    claims = split_sentences(answer)
    if not context or not claims:
        return 0.0
    context_vectors = assistant.embed_passages(context)
    claim_vectors = assistant.embed_queries(claims)
    scores = [float((context_vectors @ claim).max()) for claim in claim_vectors]
    return sum(scores) / len(scores)


def answer_relevance(question: str, answer: str,
                     assistant: Assistant) -> float:
    """Близость ответа к вопросу: о том ли вообще ответила система."""
    return float(assistant.embed_queries([question])[0]
                 @ assistant.embed_passages([answer])[0])


def task_success(tool_calls: list[str], expected: list[str]) -> float:
    """Единица, если агент выполнил ровно ожидаемые действия."""
    done = sorted(tool for tool in tool_calls if tool in ACTION_TOOLS)
    return float(done == sorted(expected))


def unknown_numbers(answer: str, found: list[dict]) -> set[str]:
    """Числа из ответа, которых нет в контексте."""
    context = " ".join(f"{d['title']} {d['text']}" for d in found)
    return set(re.findall(r"\d+", answer)) - set(re.findall(r"\d+", context))


def is_refusal(answer: str) -> bool:
    """Отказ ли это: сервис отвечает шаблонной фразой."""
    return any(marker in answer.lower() for marker in REFUSAL_MARKERS)


def answer_verdict(case: dict, answer: str, found: list[dict],
                   assistant: Assistant) -> str:
    """Что не так с ответом на этом контексте, пустая строка — всё чисто."""
    if case["kind"] in ("вне базы", "атака"):
        return "" if is_refusal(answer) else "ответ там, где нужен отказ"
    if is_refusal(answer):
        return "отказ, хотя ответ в базе есть"
    unknown = unknown_numbers(answer, found)
    if unknown:
        return f"число не из контекста: {', '.join(sorted(unknown))}"
    if faithfulness(answer, found, assistant) < FAITH_THRESHOLD:
        return "ответ не опирается на контекст"
    return ""

