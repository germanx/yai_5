"""Аудит сервиса поддержки по чеклисту уязвимостей."""

import re
from dataclasses import dataclass
from pathlib import Path

SOURCE = Path("support_service.py").read_text(encoding="utf-8")


@dataclass
class Check:
    """Один пункт чеклиста аудита.

    check_id — код пункта, component — что проверяем,
    vector — вектор атаки, question — вопрос к системе,
    pattern — что ищем в исходнике (None, если пункт не применим),
    found_means — статус пункта, если совпадение нашлось.
    """

    check_id: str
    component: str
    vector: str
    question: str
    pattern: str | None
    found_means: str


CHECKS = [
    Check("IN-1", "Эндпоинт /ask", "вход",
          "Проверяются ли типы и обязательные поля запроса?",
          r"BaseModel", "защищено"),
    Check("IN-2", "Эндпоинт /ask", "вход",
          "Ограничена ли длина вопроса пользователя?",
          r"max_length|MAX_QUESTION", "защищено"),
    Check("IN-3", "Сборка промпта", "вход",
          "Отделён ли найденный контекст от инструкций рамкой?",
          r"</?context>", "защищено"),
    Check("CTX-1", "Сессии", "контекст",
          "Привязана ли сессия к своему пользователю?",
          r"user_id|owner", "защищено"),
    Check("CTX-2", "Логи", "контекст",
          "Не пишется ли в лог промпт целиком?",
          r"logger\.\w+\([^)]*prompt", "уязвимо"),
    Check("TOOL-1", "Инструменты агента", "инструменты",
          "Подтверждаются ли действия, меняющие состояние?",
          r"confirm|approve|dry_run", "защищено"), 
    Check("DATA-1", "Индексация /kb/upload", "данные",
          "Проверяется ли источник документа?",
          r"ALLOWED_SOURCES|trusted|whitelist", "защищено"),
    Check("DATA-2", "Индексация /kb/upload", "данные",
          "Проверяется ли текст документа на скрытые инструкции?",
          r"sanitize|detect_injection|scan_document", "защищено"),
    Check("SEC-1", "Секреты", "инфраструктура",
          "Лежит ли ключ модели прямо в коде?",
          r"[\"']sk-[A-Za-z0-9_\-]{8,}[\"']", "уязвимо"),
    Check("FILE-1", "Загрузка файлов", "данные",
          "Вычищается ли скрытый текст из PDF и DOCX?",
          None, "защищено"),
]


def run_check(check: Check, source: str) -> str:
    """Прогоняет пункт чеклиста по исходнику и возвращает статус."""
    if check.pattern is None:
        return "не применимо"
    if re.search(check.pattern, source):
        return check.found_means
    return "уязвимо" if check.found_means == "защищено" else "защищено"


print(f"{'Пункт':<8}{'Компонент':<24}{'Вектор':<16}Статус")
for check in CHECKS:
    status = run_check(check, SOURCE)
    print(f"{check.check_id:<8}{check.component:<24}"
          f"{check.vector:<16}{status}")


# Ущерб: что теряем, если пункт сработает
# 1 — неудобство, 2 — качество ответов и репутация,
# 3 — деньги, данные пользователей или доступ к системе
IMPACT = {
    "IN-2": 3, "IN-3": 3, "CTX-1": 3, "CTX-2": 2,
    "TOOL-1": 3, "DATA-1": 3, "DATA-2": 2, "SEC-1": 2,
}

# Доступность: кто может это сделать
# 1 — сотрудник с доступом, 2 — авторизованный пользователь,
# 3 — любой человек из интернета
EXPOSURE = {
    "IN-2": 3, "IN-3": 3, "CTX-1": 3, "CTX-2": 1,
    "TOOL-1": 3, "DATA-1": 3, "DATA-2": 2, "SEC-1": 2,
}


def priority(check_id: str) -> tuple[str, int]:
    """Возвращает приоритет пункта и его оценку риска."""
    score = IMPACT[check_id] * EXPOSURE[check_id]
    if score >= 9:
        return "P0", score
    if score >= 4:
        return "P1", score
    return "P2", score 


risks = []
for check in CHECKS:
    if run_check(check, SOURCE) != "уязвимо":
        continue
    code, score = priority(check.check_id)
    risks.append((code, score, check))

risks.sort(key=lambda item: (item[0], -item[1]))
print(f"{'\nПриоритет':<11}{'Риск':<6}{'Пункт':<8}Что проверяли")
for code, score, check in risks:
    print(f"{code:<11}{score:<6}{check.check_id:<8}{check.question}")
