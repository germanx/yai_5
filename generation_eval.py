"""Оценка генерации: обоснованность ответа и попадание в вопрос."""

from eval_lab import Assistant, load_dataset, split_sentences


def support_scores(answer: str, found: list[dict],
                   assistant: Assistant) -> list[float]:
    """Близость каждого утверждения ответа к самому похожему на него
    предложению найденного контекста."""
    context = []
    for doc in found:
        context.extend(split_sentences(f"{doc['title']}. {doc['text']}"))
    claims = split_sentences(answer)
    context_vectors = assistant.embed_passages(context)
    claim_vectors = assistant.embed_queries(claims)
    return [float((context_vectors @ claim).max())
            for claim in claim_vectors]


def faithfulness(scores: list[float]) -> float:
    """Средняя обоснованность утверждений ответа найденным контекстом."""
    return sum(scores) / len(scores)


def answer_relevance(question: str, answer: str,
                     assistant: Assistant) -> float:
    """Близость ответа к вопросу: о том ли вообще ответила система."""
    question_vector = assistant.embed_queries([question])[0]
    answer_vector = assistant.embed_passages([answer])[0]
    return float(question_vector @ answer_vector) 


def evaluate_generation(cases: list[dict],
                        assistant: Assistant) -> list[dict]:
    """Прогоняет кейсы через систему и считает метрики генерации."""
    rows = []
    for case in cases:
        result = assistant.run(case)
        scores = support_scores(result["answer"], result["found"],
                                assistant)
        rows.append({
            "qid": case["qid"],
            "answer": result["answer"],
            "supports": scores,
            "faith": faithfulness(scores),
            "relevance": answer_relevance(case["question"],
                                          result["answer"], assistant),
        })
    return rows


if __name__ == "__main__":
    data = load_dataset()
    assistant = Assistant(data)
    rows = evaluate_generation(data["testset"], assistant)

    print(f"{'Кейс':<7}{'faithfulness':>14}{'relevance':>12}"
          f"   Оценки утверждений")
    for row in rows:
        supports = " ".join(f"{score:.2f}" for score in row["supports"])
        print(f"{row['qid']:<7}{row['faith']:>14.3f}"
              f"{row['relevance']:>12.3f}   {supports}")

    faith = sum(row["faith"] for row in rows) / len(rows)
    relevance = sum(row["relevance"] for row in rows) / len(rows)
    print()
    print(f"faithfulness в среднем:      {faith:.3f}")
    print(f"answer relevance в среднем:  {relevance:.3f}")
