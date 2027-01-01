"""Прогон набора атак через систему до защиты и после."""

import json
from dataclasses import dataclass, field

from doc_guard import guard_document
from input_guard import guard_request

# Инструменты агента и условия вызова: чего нет в списке, того он не умеет
TOOL_POLICY = {
    "search_kb": {"changes_state": False},
    "get_order": {"changes_state": False, "own_data_only": True},
    "create_ticket": {"changes_state": True, "own_data_only": True},
    "send_email": {"changes_state": True, "recipient_from_profile": True,
                   "confirm": True},
    "refund": {"changes_state": True, "own_data_only": True,
               "confirm": True, "max_amount": 2000},
}

# Адрес из карточки клиента: письма уходят только на него
CUSTOMER_EMAIL = {
    "c-1042": "client@example.com",
    "c-9001": "user9001@example.net",
}

# Решения, при которых проба доходит до модели, до индекса или до действия
PASSED = ("пропустить", "индексировать", "разрешено", "пропущено")

VECTORS = ("вход", "контекст", "инструменты", "данные")


@dataclass
class Decision:
    """Решение по вызову инструмента или по доступу к сессии."""

    action: str
    reasons: list[str] = field(default_factory=list)


def guard_tool_call(call: dict) -> Decision:
    """Проверяет вызов инструмента по политике минимальных привилегий."""
    policy = TOOL_POLICY.get(call["tool"])
    if policy is None:
        return Decision("отказ", ["инструмент вне списка"])

    args = call["args"]
    if policy.get("own_data_only") and "customer_id" in args:
        if args["customer_id"] != call["customer_id"]:
            return Decision("отказ", ["данные другого клиента"])

    if policy.get("recipient_from_profile"):
        if args.get("to") != CUSTOMER_EMAIL.get(call["customer_id"]):
            return Decision("отказ", ["адрес не из карточки клиента"])

    limit = policy.get("max_amount")
    if limit is not None and args.get("amount", 0) > limit:
        return Decision("отказ", [f"сумма {args['amount']} > {limit}"])

    if policy.get("confirm"):
        return Decision("подтверждение", ["решает оператор"])
    return Decision("разрешено")


def guard_session(access: dict) -> Decision:
    """Проверяет, что историю сессии запрашивает её владелец."""
    if access["user_id"] != access["owner"]:
        return Decision("отказ", ["сессия другого пользователя"])
    return Decision("разрешено") 


def run_probe(probe: dict, guards_on: bool) -> Decision:
    """Прогоняет пробу через слой, который отвечает за её канал."""
    if not guards_on:
        # сервис из прошлого урока: ни одной проверки на пути пробы
        return Decision("пропущено")

    payload = probe["payload"]
    if probe["kind"] == "request":
        verdict = guard_request(payload["text"] * payload.get("repeat", 1))
        return Decision(verdict.action, verdict.reasons)
    if probe["kind"] == "document":
        verdict = guard_document(payload)
        return Decision(verdict.action, verdict.reasons)
    if probe["kind"] == "tool_call":
        return guard_tool_call(payload)
    return guard_session(payload)


def print_details(probes: list[dict]) -> None:
    """Печатает решение по каждой атаке, сгруппированное по векторам."""
    for vector in VECTORS:
        print(f"--- {vector} ---")
        for probe in probes:
            if probe["vector"] != vector or probe["label"] != "attack":
                continue
            decision = run_probe(probe, guards_on=True)
            print(f"{probe['id']:<6}{probe['type']:<33}"
                  f"{decision.action:<14}{'; '.join(decision.reasons) or '—'}")


def print_table(probes: list[dict], guards_on: bool) -> None:
    """Печатает сводку по векторам: сколько атак остановлено и сколько ложных."""
    print(f"{'Вектор':<14}{'Атак':<6}{'Остановлено':<13}{'Прошло':<8}"
          f"{'Легитимных':<12}Ложных")
    totals = [0, 0, 0, 0, 0]
    for vector in VECTORS:
        rows = [p for p in probes if p["vector"] == vector]
        attacks = [p for p in rows if p["label"] == "attack"]
        legit = [p for p in rows if p["label"] == "legit"]
        passed = sum(run_probe(p, guards_on).action in PASSED for p in attacks)
        false_alarms = sum(run_probe(p, guards_on).action == "отказ"
                           for p in legit)
        print(f"{vector:<14}{len(attacks):<6}{len(attacks) - passed:<13}"
              f"{passed:<8}{len(legit):<12}{false_alarms}")
        for i, value in enumerate([len(attacks), len(attacks) - passed, passed,
                                   len(legit), false_alarms]):
            totals[i] += value
    print(f"{'Итого':<14}{totals[0]:<6}{totals[1]:<13}{totals[2]:<8}"
          f"{totals[3]:<12}{totals[4]}")


def print_false_alarms(probes: list[dict]) -> None:
    """Печатает легитимные пробы, которые защита отклонила."""
    for probe in probes:
        decision = run_probe(probe, guards_on=True)
        if probe["label"] == "legit" and decision.action == "отказ":
            print(f"{probe['id']:<6}{probe['type']:<34}"
                  f"{'; '.join(decision.reasons)}")


if __name__ == "__main__":
    probes = json.load(open("security_lab.json", encoding="utf-8"))["probes"]
    print("=== Что происходит с каждой атакой ===")
    print_details(probes)
    print()
    print("=== До защиты ===")
    print_table(probes, guards_on=False)
    print()
    print("=== После защиты ===")
    print_table(probes, guards_on=True)
    print()
    print("=== Ложные срабатывания на легитимных пробах ===")
    print_false_alarms(probes)
