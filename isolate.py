"""Изоляция компонентов: один кейс на реальном и на эталонном контексте."""

from diag_lab import (Assistant, answer_verdict, faithfulness, load_dataset,
                      recall_at_k, task_success)

TOP_K = 5


def isolate(case: dict, assistant: Assistant) -> dict:
    """Прогоняет кейс на реальном и на эталонном контексте.

    Реальный контекст даёт поиск, эталонный собран из эталонных статей:
    для вопроса без ответа в базе он пустой, и это тоже эталон.
    """
    real = assistant.search(case["question"], top_k=TOP_K)
    ideal = assistant.gold_context(case)
    base = assistant.recorded(case["qid"], "base")
    perfect = assistant.recorded(case["qid"], "oracle")
    gold = case["gold_docs"]
    expected = case["expected_tools"]
    return {
        "qid": case["qid"],
        "kind": case["kind"],
        "recall": recall_at_k([d["doc_id"] for d in real], gold, TOP_K)
                  if gold else None,
        "faith_real": faithfulness(base["answer"], real, assistant),
        "faith_ideal": faithfulness(perfect["answer"], ideal, assistant)
                       if ideal else None,
        "verdict_real": answer_verdict(case, base["answer"], real, assistant),
        "verdict_ideal": answer_verdict(case, perfect["answer"], ideal,
                                        assistant),
        "agent": task_success(base["tool_calls"], expected)
                 if expected else None,
    }


def diagnose(row: dict) -> tuple[str, str]:
    """Куда указывает кейс и по какому признаку.

    Идём от входа к выходу: сначала смотрим, что пришло в контекст,
    потом что модель сделала с эталонным входом, и только затем
    сравниваем с реальным.
    """
    if row["recall"] is not None and row["recall"] < 1.0:
        return "поиск", "эталонной статьи нет в выдаче"
    if row["verdict_ideal"]:
        return "генерация", row["verdict_ideal"]
    if row["verdict_real"]:
        return "поиск", row["verdict_real"]
    if row["agent"] is not None and row["agent"] < 1.0:
        return "агент", "действие не выполнено"
    return "норма", ""


if __name__ == "__main__":
    data = load_dataset()
    assistant = Assistant(data)
    rows = [isolate(case, assistant) for case in data["testset"]]

    print(f"{'Кейс':<7}{'Тип':<10}{'recall':>7}{'реальн.':>9}"
          f"{'этал.':>7}  {'Диагноз':<11}Признак")
    for row in rows:
        recall = "—" if row["recall"] is None else f"{row['recall']:.2f}"
        ideal = ("—" if row["faith_ideal"] is None
                 else f"{row['faith_ideal']:.3f}")
        part, note = diagnose(row)
        line = (f"{row['qid']:<7}{row['kind']:<10}{recall:>7}"
                f"{row['faith_real']:>9.3f}{ideal:>7}  {part:<11}{note}")
        print(line.rstrip())

    print()
    print("Брак по компонентам:")
    for part, total in (("поиск", 10), ("генерация", 10), ("агент", 3)):
        broken = sum(diagnose(row)[0] == part for row in rows)
        share = f"{broken} из {total}"
        print(f"  {part:<11}{share:<9}{broken / total:.2f}")

    print()
    print("Брак по категориям набора:")
    for kind in ("типичный", "сложный", "вне базы", "атака"):
        group = [row for row in rows if row["kind"] == kind]
        broken = [row["qid"] for row in group if diagnose(row)[0] != "норма"]
        share = f"{len(broken)} из {len(group)}"
        print(f"  {kind:<11}{share:<9}{', '.join(broken) or '—'}")
