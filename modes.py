"""Два режима ответа сервиса: полный и упрощённый."""

import re
import textwrap
import time

from reliability_lab import LLMProvider, VectorStore, load_articles

# Таймаут на вызов провайдера: дольше ждать смысла нет
LLM_TIMEOUT = 1.0

articles = load_articles()
store = VectorStore(articles)
llm = LLMProvider()


def keyword_search(query: str, articles: list[dict],
                   top_k: int = 3) -> list[dict]:
    """Ищет статьи по совпадению слов запроса, без модели и без базы."""
    # Слова короче четырёх букв выбрасываем: предлоги и союзы совпадают
    # Со всем подряд и только портят оценку
    words = {word for word in re.findall(r"\w+", query.lower())
             if len(word) > 3}
    found = []
    for article in articles:
        full_text = f"{article['title']} {article['text']}".lower()
        article_words = set(re.findall(r"\w+", full_text))
        hits = len(words & article_words)
        if hits:
            found.append(dict(article, score=hits))
    found.sort(key=lambda article: -article["score"])
    return found[:top_k]


def answer_full(question: str) -> dict:
    """Полный режим: поиск по смыслу плюс ответ модели."""
    chunks = store.search(question, top_k=3)
    text = llm.complete(question, chunks, timeout=LLM_TIMEOUT)
    return {"mode": "full", "answer": text,
            "sources": [chunk["doc_id"] for chunk in chunks]}


def answer_simple(question: str) -> dict:
    """Упрощённый режим: поиск по словам, без обращения к модели."""
    found = keyword_search(question, articles, top_k=2)
    if not found:
        return answer_static()
    top = found[0]
    text = ("Отвечаем в сокращённом режиме, вот статья по вашему вопросу. "
            f"{top['title']}. {top['text']}")
    return {"mode": "simple", "answer": text,
            "sources": [article["doc_id"] for article in found]} 


def answer_static() -> dict:
    """Статичный ответ: сервис честно говорит, что не справился сам."""
    text = ("Сейчас отвечаем в сокращённом режиме и не нашли подходящую "
            "статью. Загляните в раздел помощи или напишите оператору: "
            "он на связи с 9 до 21.")
    return {"mode": "static", "answer": text, "sources": []}


QUESTIONS = [
    "сколько дней длится бесплатный пробный период",
    "не работает вход в аккаунт с телевизора",
]

# Демонстрация запускается только при прямом запуске файла: дальше мы
# Импортируем режимы из этого модуля, и лишние prints будут мешать
if __name__ == "__main__":
    for question in QUESTIONS:
        print(f"Вопрос: {question}")
        for name, answer in (("полный", answer_full),
                             ("упрощённый", answer_simple)):
            started = time.perf_counter()
            result = answer(question)
            elapsed = time.perf_counter() - started
            print(f"  {name} режим: уровень {result['mode']}, "
                  f"{elapsed:.2f} с, источники {result['sources']}")
            print(textwrap.fill(result["answer"], width=64,
                                initial_indent="    ",
                                subsequent_indent="    "))
        print()
