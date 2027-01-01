"""Оценка поиска: recall@5 и доля запросов с золотой статьёй на первом месте."""

from eval_lab import Assistant, load_dataset

TOP_K = 5


def recall_at_k(found_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Доля золотых статей, попавших в первые k результатов поиска."""
    top = found_ids[:k]
    return len(set(top) & set(gold_ids)) / len(gold_ids)


def hit_at_1(found_ids: list[str], gold_ids: list[str]) -> float:
    """Единица, если на первом месте выдачи стоит золотая статья."""
    return float(found_ids[0] in gold_ids)


def context_chars(found: list[dict]) -> int:
    """Число символов в заголовках и текстах найденного контекста."""
    context = "\n".join(f"{doc['title']}. {doc['text']}" for doc in found)
    return len(context)


def evaluate_retrieval(cases: list[dict], assistant: Assistant,
                       k: int = TOP_K) -> list[dict]:
    """Прогоняет кейсы через поиск и считает метрики по каждому.

    У кейсов без золотой разметки метрики остаются пустыми: делить на
    ноль золотых статей нечем.
    """
    rows = []
    for case in cases:
        found = assistant.search(case["question"], top_k=k)
        found_ids = [doc["doc_id"] for doc in found]
        gold = case["gold_docs"]
        rows.append({
            "qid": case["qid"],
            "kind": case["kind"],
            "gold": gold,
            "found_ids": found_ids,
            "recall": recall_at_k(found_ids, gold, k) if gold else None,
            "hit1": hit_at_1(found_ids, gold) if gold else None,
            "context_chars": context_chars(found),
        })
    return rows


def average(rows: list[dict], name: str) -> float:
    """Среднее по метрике, считается только по кейсам с разметкой."""
    values = [row[name] for row in rows if row[name] is not None]
    return sum(values) / len(values) 


if __name__ == "__main__":
    data = load_dataset()
    assistant = Assistant(data)
    rows = evaluate_retrieval(data["testset"], assistant)

    metric_name = f"recall@{TOP_K}"
    print(f"{'Кейс':<7}{'Тип':<12}{'Золотые':<18}"
          f"{metric_name:>10}{'hit@1':>8}{'контекст':>11}")
    for row in rows:
        gold = ", ".join(row["gold"]) if row["gold"] else "—"
        recall = "—" if row["recall"] is None else f"{row['recall']:.2f}"
        hit = "—" if row["hit1"] is None else f"{row['hit1']:.2f}"
        print(f"{row['qid']:<7}{row['kind']:<12}{gold:<18}"
              f"{recall:>10}{hit:>8}{row['context_chars']:>11}")

    print()
    print(f"{metric_name}: {average(rows, 'recall'):.3f}")
    print(f"hit@1:    {average(rows, 'hit1'):.3f}")
    print(f"символов контекста в среднем: "
          f"{average(rows, 'context_chars'):.1f}")
    