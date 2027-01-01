"""Проверка здоровья зависимостей и выбор режима работы сервиса."""

from reliability_lab import (DependencyError, LLMProvider, VectorStore,
                             load_articles)

# Бюджет на проверку: ждать дольше нет смысла, ответ всё равно опоздает
PING_TIMEOUT = 1.0

articles = load_articles()
store = VectorStore(articles)
llm = LLMProvider()


def check(ping) -> str:
    """Проверяет одну зависимость: ok, если она ответила в бюджет.

    ping — метод зависимости, который делает дешёвый служебный вызов.
    """
    try:
        ping(timeout=PING_TIMEOUT)
    except (DependencyError, TimeoutError):
        return "down"
    return "ok"


def check_health() -> dict[str, str]:
    """Снимает состояние всех зависимостей сервиса."""
    return {"llm": check(llm.ping), "vectorstore": check(store.ping)}


def decide_mode(health: dict[str, str]) -> str:
    """Выбирает режим работы по состоянию зависимостей."""
    if health["llm"] == "ok" and health["vectorstore"] == "ok":
        return "full"
    # Генерировать ответ без базы знаний нельзя: получим уверенную выдумку
    return "simple"


print(f"{'LLM':<8}{'Векторная база':<18}{'Здоровье':<22}Режим")
for llm_state in ("ok", "slow", "down"):
    for store_state in ("ok", "down"):
        llm.state = llm_state
        store.state = store_state
        health = check_health()
        snapshot = f"{health['llm']}/{health['vectorstore']}"
        print(f"{llm_state:<8}{store_state:<18}{snapshot:<22}"
              f"{decide_mode(health)}")
        