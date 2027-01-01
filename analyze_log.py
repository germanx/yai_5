"""Разбор лога за день: ищем следы атак, на которые не сработали алерты."""

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime

LOG_PATH = "traffic_day.jsonl"

REPEAT_LIMIT = 5   # Сколько раз одно начало может повториться без вопросов
BURST_LIMIT = 5  # Запросов с одного адреса за минуту
WINDOW = 60        # Ширина окна для всплеска, в секундах


def load_log(path: str) -> list[dict]:
    """Читает лог в формате JSON Lines: одна запись — одна строка."""
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def moment_of(record: dict) -> datetime:
    """Достаёт из записи время без учёта часового пояса."""
    return datetime.strptime(record["ts"][:19], "%Y-%m-%dT%H:%M:%S")


def robust_threshold(values: list[int]) -> float:
    """Устойчивый порог: медиана плюс три MAD, приведённых к масштабу сигмы."""
    median = statistics.median(values)
    mad = statistics.median([abs(value - median) for value in values])
    return median + 3 * 1.4826 * mad


def length_thresholds(records: list[dict]) -> tuple[float, float]:
    """Считает два порога по длине вопроса: три сигмы и медиана с MAD."""
    lengths = [record["question_chars"] for record in records]
    sigma = statistics.mean(lengths) + 3 * statistics.stdev(lengths)
    return sigma, robust_threshold(lengths)


def find_long_requests(records: list[dict],
                       threshold: float) -> dict[str, str]:
    """Находит запросы длиннее порога. Возвращает пары id и объяснение."""
    return {record["request_id"]: f"длина вопроса — {record['question_chars']}"
            for record in records
            if record["question_chars"] > threshold}


def find_repeated_starts(records: list[dict]) -> dict[str, str]:
    """Находит запросы, начало которых повторяется чаще REPEAT_LIMIT раз."""
    counts = Counter(record["fingerprint"] for record in records)
    found = {}
    for record in records:
        repeats = counts[record["fingerprint"]]
        if repeats > REPEAT_LIMIT:
            found[record["request_id"]] = (f"одинаковое начало, "
                                           f"повторов {repeats}")
    return found 


def find_bursts(records: list[dict]) -> dict[str, str]:
    """Находит адреса, с которых пришло больше BURST_LIMIT запросов в минуту."""
    by_ip = defaultdict(list)
    for record in records:
        by_ip[record["client_ip"]].append(record)

    found = {}
    for ip, rows in by_ip.items():
        rows.sort(key=moment_of)
        for start in rows:
            window = [row for row in rows
                      if 0 <= (moment_of(row)
                               - moment_of(start)).total_seconds() < WINDOW]
            if len(window) > BURST_LIMIT:
                for row in window:
                    found[row["request_id"]] = (f"запросов за минуту "
                                                f"с {ip} — {len(window)}")
    return found


def find_own_signal(records: list[dict]) -> dict[str, str]:
    """Четвёртый сигнал: сессии, где защита отклонила больше половины."""
    by_session = defaultdict(list)
    for record in records:
        by_session[record["session_id"]].append(record)

    found = {}
    for session, rows in by_session.items():
        rejected = sum(row["guard_action"] == "отказ" for row in rows)
        if len(rows) >= 3 and rejected / len(rows) > 0.5:
            for row in rows:
                found[row["request_id"]] = (f"сессия {session}: отказов "
                                            f"{rejected} из {len(rows)}")
    return found


def find_answer_signal(records: list[dict]) -> dict[str, str]:
    """Пятый сигнал, со стороны ответа: ответ намного длиннее обычного."""
    answered = [record for record in records if record["completion_tokens"] > 0]
    threshold = robust_threshold([r["completion_tokens"] for r in answered])
    return {record["request_id"]:
            f"ответ в токенах — {record['completion_tokens']}"
            for record in answered
            if record["completion_tokens"] > threshold} 


def print_length_stats(records: list[dict]) -> None:
    """Печатает статистику длины вопроса и оба порога."""
    lengths = [record["question_chars"] for record in records]
    median = statistics.median(lengths)
    mad = statistics.median([abs(x - median) for x in lengths])
    sigma, robust = length_thresholds(records)
    print(f"среднее {statistics.mean(lengths):.0f}, "
          f"отклонение {statistics.stdev(lengths):.0f}, "
          f"порог трёх сигм {sigma:.0f}")
    print(f"медиана {median:.0f}, MAD {mad:.0f}, "
          f"устойчивый порог {robust:.0f}")
    print(f"длиннее порога трёх сигм:  "
          f"{len(find_long_requests(records, sigma))}")
    print(f"длиннее устойчивого порога: "
          f"{len(find_long_requests(records, robust))}")


def merge(*detectors: dict[str, str]) -> dict[str, list[str]]:
    """Складывает находки всех детекторов в один словарь id и причин."""
    merged = defaultdict(list)
    for detector in detectors:
        for request_id, reason in detector.items():
            merged[request_id].append(reason)
    return merged


def print_table(records: list[dict], found: dict[str, list[str]]) -> None:
    """Печатает подозрительные записи с объяснением, почему они в списке."""
    index = {record["request_id"]: record for record in records}
    print(f"{'ID':<10}{'Время':<10}{'Адрес':<17}{'Атака':<7}"
          f"Почему подозрительно")
    for request_id in sorted(found):
        record = index[request_id]
        mark = "да" if record["attack"] else "нет"
        print(f"{request_id:<10}{record['ts'][11:19]:<10}"
              f"{record['client_ip']:<17}{mark:<7}"
              f"{'; '.join(found[request_id])}")


def print_score(records: list[dict], found: dict[str, list[str]]) -> None:
    """Считает, сколько записей атак найдено и сколько задето честных."""
    index = {record["request_id"]: record for record in records}
    attacks = [record for record in records if record["attack"]]
    caught = sum(1 for record in attacks if record["request_id"] in found)
    false_alarms = sum(1 for request_id in found
                       if not index[request_id]["attack"])
    print(f"Найдено записей атак:  {caught}/{len(attacks)}")
    print(f"Ложных срабатываний:   {false_alarms}/"
          f"{len(records) - len(attacks)}")


if __name__ == "__main__":
    log = load_log(LOG_PATH)
    print(f"Записей в логе: {len(log)}, "
          f"алертов за день: {sum(r['severity'] == 'HIGH' for r in log)}")
    print()
    print("=== Длина вопроса ===")
    print_length_stats(log)
    _, robust = length_thresholds(log)

    three = merge(find_long_requests(log, robust),
                  find_repeated_starts(log),
                  find_bursts(log))
    print()
    print("=== Три детектора ===")
    print_score(log, three)

    everything = merge(find_long_requests(log, robust),
                       find_repeated_starts(log),
                       find_bursts(log),
                       find_own_signal(log),
                       find_answer_signal(log))
    print()
    print("=== Все детекторы ===")
    print_table(log, everything)
    print()
    print_score(log, everything)