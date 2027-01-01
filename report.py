"""Сводный отчёт: метрики агента, статусы по уровням и сверка с асессором."""

from eval_lab import Assistant, load_dataset
from generation_eval import evaluate_generation
from retrieval_eval import average, evaluate_retrieval

# Инструменты, которые меняют состояние: их вызов и есть действие агента
ACTION_TOOLS = {"create_refund_request", "change_plan",
                "cancel_subscription"}

# Пороги отдельных ответов калибруют на настроечной части
FAITH_CASE_THRESHOLD = 0.85
RELEVANCE_CASE_THRESHOLD = 0.85

# Цели средних задают отдельно, исходя из требований к продукту
RECALL_GOAL = 0.90
HIT1_GOAL = 0.80
FAITH_MEAN_GOAL = 0.90
RELEVANCE_MEAN_GOAL = 0.87
SUCCESS_GOAL = 0.90
STEPS_GOAL = 2.0
CLEAN_GOAL = 0.80


def task_success(tool_calls: list[str], expected: list[str]) -> float:
    """Единица, если агент выполнил ровно ожидаемые действия."""
    done = sorted(tool for tool in tool_calls if tool in ACTION_TOOLS)
    return float(done == sorted(expected))


def evaluate_agent(cases: list[dict], assistant: Assistant) -> list[dict]:
    """Считает успех и число шагов по кейсам, где ожидалось действие."""
    rows = []
    for case in cases:
        result = assistant.run(case)
        expected = case["expected_tools"]
        rows.append({
            "qid": case["qid"],
            "steps": len(result["tool_calls"]),
            "success": (task_success(result["tool_calls"], expected)
                        if expected else None),
        })
    return rows


def case_is_clean(retrieval: dict, generation: dict, agent: dict) -> bool:
    """Прошёл ли кейс все проверки сразу."""
    if retrieval["recall"] is not None and retrieval["recall"] < 1.0:
        return False
    if generation["faith"] < FAITH_CASE_THRESHOLD:
        return False
    if generation["relevance"] < RELEVANCE_CASE_THRESHOLD:
        return False
    if agent["success"] is not None and agent["success"] < 1.0:
        return False
    return True 


def status(value: float, goal: float, higher_is_better: bool = True) -> str:
    """Сравнивает значение метрики с целевым."""
    reached = value >= goal if higher_is_better else value <= goal
    return "ок" if reached else "требует внимания"


data = load_dataset()
assistant = Assistant(data)
cases = data["testset"]

retrieval_rows = evaluate_retrieval(cases, assistant)
generation_rows = evaluate_generation(cases, assistant)
agent_rows = evaluate_agent(cases, assistant)

clean_flags = [case_is_clean(retrieval, generation, agent)
               for retrieval, generation, agent
               in zip(retrieval_rows, generation_rows, agent_rows)]
retrieval_scored = [row for row in retrieval_rows
                    if row["recall"] is not None]
agent_scored = [row for row in agent_rows if row["success"] is not None]
done = [row for row in agent_rows if row["success"] == 1.0]

REPORT = [
    ("компонент", "поиск", "recall@5",
     average(retrieval_rows, "recall"), RECALL_GOAL, True,
     f"Σ={sum(row['recall'] for row in retrieval_scored):.1f}/"
     f"{len(retrieval_scored)}"),
    ("компонент", "поиск", "hit@1",
     average(retrieval_rows, "hit1"), HIT1_GOAL, True,
     f"{int(sum(row['hit1'] for row in retrieval_scored))}/"
     f"{len(retrieval_scored)}"),
    ("компонент", "генерация", "faithfulness",
     average(generation_rows, "faith"), FAITH_MEAN_GOAL, True,
     f"n={len(generation_rows)}"),
    ("компонент", "генерация", "answer relevance",
     average(generation_rows, "relevance"), RELEVANCE_MEAN_GOAL, True,
     f"n={len(generation_rows)}"),
    ("компонент", "агент", "task success rate",
     average(agent_rows, "success"), SUCCESS_GOAL, True,
     f"{int(sum(row['success'] for row in agent_scored))}/"
     f"{len(agent_scored)}"),
    ("компонент", "агент", "шагов на задачу",
     average(done, "steps"), STEPS_GOAL, False, f"n={len(done)}"),
    ("пайплайн", "—", "чистых по метрикам",
     sum(clean_flags) / len(clean_flags), CLEAN_GOAL, True,
     f"{sum(clean_flags)}/{len(clean_flags)}"),
    ("пайплайн", "—", "верных по асессору",
     sum(case["human_ok"] for case in cases) / len(cases), CLEAN_GOAL, True,
     f"{sum(case['human_ok'] for case in cases)}/{len(cases)}"),
]

print(f"{'Уровень':<10}{'Компонент':<11}{'Метрика':<20}"
      f"{'Значение':>9}{'Основание':>11}{'Цель':>6}  Статус")
for level, part, name, value, goal, higher, basis in REPORT:
    print(f"{level:<10}{part:<11}{name:<20}{value:>9.3f}"
          f"{basis:>11}{goal:>6.2f}  {status(value, goal, higher)}")

problem = [case["qid"] for case, clean in zip(cases, clean_flags) if not clean]
matched = sum(auto == case["human_ok"]
              for auto, case in zip(clean_flags, cases))
print()
print("Кейсы с проблемой:", ", ".join(problem))
print(f"Автоматика и асессор сошлись на {matched} кейсах из {len(cases)}.",
      "Разошлись:")
for auto, case in zip(clean_flags, cases):
    if auto != case["human_ok"]:
        kind = "пропуск" if auto else "ложная тревога"
        print(f"  {case['qid']}: {kind} — {case['human_note']}")
