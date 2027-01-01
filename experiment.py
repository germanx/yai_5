"""Эксперименты: одна гипотеза — одно изменение — одна таблица."""

from diag_lab import (Assistant, context_chars, hit_at_1, load_dataset,
                      recall_at_k, task_success)

TOP_K = 5
METRICS = ("recall@5", "hit@1", "успех агента", "контекст")


def measure(cases: list[dict], assistant: Assistant, run: str = "base",
            score_threshold: float | None = None) -> dict:
    """Метрики компонентов для одной конфигурации системы."""
    recall, hit, success, chars = [], [], [], []
    for case in cases:
        found = assistant.search(case["question"], top_k=TOP_K,
                                 score_threshold=score_threshold)
        found_ids = [doc["doc_id"] for doc in found]
        if case["gold_docs"]:
            recall.append(recall_at_k(found_ids, case["gold_docs"], TOP_K))
            hit.append(hit_at_1(found_ids, case["gold_docs"]))
        if case["expected_tools"]:
            calls = assistant.recorded(case["qid"], run)["tool_calls"]
            success.append(task_success(calls, case["expected_tools"]))
        chars.append(context_chars(found))
    return {
        "recall@5": sum(recall) / len(recall),
        "hit@1": sum(hit) / len(hit),
        "успех агента": sum(success) / len(success),
        "контекст": sum(chars) / len(chars),
    }


def show(name: str, value: float) -> str:
    """Форматирует метрику: доли с тремя знаками, символы с одним."""
    return f"{value:.1f}" if name == "контекст" else f"{value:.3f}"


def moved(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """Делит метрики на сдвинувшиеся и оставшиеся на месте."""
    changed, same = [], []
    for name in METRICS:
        delta = after[name] - before[name]
        if abs(delta) / max(abs(before[name]), 1e-9) >= 0.01:
            sign = "+" if delta > 0 else "-"
            changed.append(f"{name}: было {show(name, before[name])}, "
                           f"стало {show(name, after[name])} "
                           f"({sign}{show(name, abs(delta))})")
        else:
            same.append(name)
    return changed, same


if __name__ == "__main__":
    data = load_dataset()
    cases = data["testset"]
    plain = Assistant(data)
    patched = [data["fixes"].get(a["doc_id"], a) for a in data["articles"]]
    rewritten = Assistant(data, articles=patched)

    experiments = [
        ("база", measure(cases, plain)),
        ("правило в промпте агента",
         measure(cases, plain, run="agent_prompt")),
        ("порог сходства 0.83",
         measure(cases, plain, score_threshold=0.83)),
        ("статья kb-090 переписана", measure(cases, rewritten)),
    ]

    print(f"{'Конфигурация':<26}" + "".join(f"{name:>14}" for name in METRICS))
    for title, values in experiments:
        print(f"{title:<26}"
              + "".join(f"{show(name, values[name]):>14}" for name in METRICS))

    print()
    base = experiments[0][1]
    for title, values in experiments[1:]:
        changed, same = moved(base, values)
        print(f"{title}:")
        for line in changed:
            print(f"    {line}")
        print(f"    без изменений: {', '.join(same)}")