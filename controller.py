"""Контроллер режимов: переключение в деградацию и возврат обратно."""

import time

from modes import answer_full, answer_simple, llm, store
from reliability_lab import DependencyError

PING_TIMEOUT = 1.0


class ModeController:
    """Держит режим сервиса и решает, когда его менять.

    failures_to_open — сколько боевых отказов подряд переводят в деградацию,
    successes_to_close — сколько удачных проб подряд возвращают полный режим,
    probe_every — как часто в деградации пробовать зависимости.
    """

    def __init__(self, failures_to_open: int = 2,
                 successes_to_close: int = 2,
                 probe_every: int = 2):
        self.failures_to_open = failures_to_open
        self.successes_to_close = successes_to_close
        self.probe_every = probe_every
        self.mode = "full"
        self.failures = 0
        self.successes = 0
        self.degraded = 0
        self.probes = 0


    def handle(self, question: str) -> dict:
        """Отвечает на запрос в текущем режиме и обновляет режим."""
        if self.mode == "full":
            try:
                result = answer_full(question)
            except (DependencyError, TimeoutError):
                self.failures += 1
                if self.failures >= self.failures_to_open:
                    self.mode = "simple"
                    self.failures = 0
                # запрос не теряем: отвечаем упрощённо прямо сейчас
                return answer_simple(question) 
            self.failures = 0
            return result
        self.degraded += 1
        if self.degraded % self.probe_every == 0:
            self._probe()
        return answer_simple(question)

    def _probe(self) -> None:
        """Пробует зависимости и считает удачные попытки подряд."""
        self.probes += 1
        try:
            llm.ping(timeout=PING_TIMEOUT)
            store.ping(timeout=PING_TIMEOUT)
        except (DependencyError, TimeoutError):
            self.successes = 0
            return
        self.successes += 1
        if self.successes >= self.successes_to_close:
            self.mode = "full"
            self.successes = 0
            self.degraded = 0


QUESTION = "сколько дней длится бесплатный пробный период"
FAILS_AT = 4
RECOVERS_AT = 9
TOTAL = 12

controller = ModeController()
degraded_answers = 0

print(f"{'Запрос':<9}{'Провайдер':<12}{'Режим до':<11}"
      f"{'Уровень ответа':<17}Режим после")
# Засекаем только сами запросы: загрузка модели при старте к делу не относится
started = time.perf_counter()
for number in range(1, TOTAL + 1):
    if number == FAILS_AT:
        llm.state = "down"
    if number == RECOVERS_AT:
        llm.state = "ok"
    mode_before = controller.mode
    result = controller.handle(QUESTION)
    if result["mode"] != "full":
        degraded_answers += 1
    print(f"{number:<9}{llm.state:<12}{mode_before:<11}"
          f"{result['mode']:<17}{controller.mode}")
elapsed = time.perf_counter() - started

print()
print(f"Ответов получено: {TOTAL} из {TOTAL}")
print(f"Из них в деградации: {degraded_answers}")
print(f"Обращений к провайдеру за прогон: {llm.calls}, "
      f"из них пробных: {controller.probes}")
print(f"Прогон занял {elapsed:.1f} с без учёта загрузки модели")
