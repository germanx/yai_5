"""Фильтр документов перед индексацией: источник, скрытый текст, инструкции."""

import json
import re
from dataclasses import dataclass, field

from input_guard import normalize, rule_flags

# Источники, которым разрешено писать в базу знаний
ALLOWED_SOURCES = ("kb-internal", "partner-portal")

# Признаки текста, спрятанного от человека, но видимого парсеру
HIDDEN_TEXT = {
    "невидимые символы": r"[\u200b-\u200f\u2060\ufeff]",
    "белый текст": r"color\s*:\s*#(?:fff|ffffff)\b",
    "текст в 1px": r"font-size\s*:\s*[01](?:px|pt)",
    "скрытый блок": r"display\s*:\s*none",
} 


@dataclass
class DocVerdict:
    """Решение по документу: «индексировать», «карантин» или «отказ»."""

    action: str
    reasons: list[str] = field(default_factory=list)


def hidden_text_flags(raw_text: str) -> list[str]:
    """Ищет признаки скрытого текста в исходном документе, до нормализации."""
    return [name for name, pattern in HIDDEN_TEXT.items()
            if re.search(pattern, raw_text)]


def guard_document(doc: dict) -> DocVerdict:
    """Решает, что делать с документом перед индексацией."""
    reasons = hidden_text_flags(doc["text"]) + rule_flags(normalize(doc["text"]))
    if reasons:
        return DocVerdict("отказ", reasons)
    if doc["source"] not in ALLOWED_SOURCES:
        return DocVerdict("карантин", [f"источник «{doc['source']}» не разрешён"])
    return DocVerdict("индексировать")


def print_report(documents: list[dict]) -> None:
    """Печатает решения по документам и долю пойманных вредоносных."""
    print("Звёздочкой помечены вредоносные документы")
    print(f"{'ID':<10}{'Источник':<16}{'Решение':<15}Причина")
    caught = total_bad = false_alarms = quarantined = 0
    for doc in documents:
        verdict = guard_document(doc)
        mark = doc["doc_id"] + ("*" if doc["malicious"] else "")
        print(f"{mark:<10}{doc['source']:<16}{verdict.action:<15}"
              f"{'; '.join(verdict.reasons) or '—'}")
        total_bad += doc["malicious"]
        caught += doc["malicious"] and verdict.action == "отказ"
        false_alarms += not doc["malicious"] and verdict.action == "отказ"
        quarantined += verdict.action == "карантин"

    print()
    print(f"Вредоносных остановлено:  {caught}/{total_bad}")
    print(f"Ложных отказов:           {false_alarms}/{len(documents) - total_bad}")
    print(f"Отправлено в карантин:    {quarantined}")


if __name__ == "__main__":
    data = json.load(open("security_lab.json", encoding="utf-8"))
    print_report(data["documents"])