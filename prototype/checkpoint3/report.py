"""Offline report. The forecast and the API journal are separate inputs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from pricing import RATES, price
from run import HERE, MODELS, SYSTEM, cases, prepare

PILOT = 1000
HOURS = 22 * 8
PEAK = 2
POWER_PRICE = 0.10
FIXED = 929 / 36 + 10 + 15 + HOURS * 0.004 * POWER_PRICE
SPEED = mean([28.89, 14.34, 13.00])
FIRST = mean([0.71, 0.75, 4.35])
HISTORY = [33, 32, 31, 34, 31, 24, 25, 23, 21, 28]


def quantiles(values):
    seq = sorted(x for x in values if x is not None)
    if not seq:
        return "0 | — | — | —"
    def rank(p):
        return seq[math.ceil(p * len(seq)) - 1]
    return f"{len(seq)} | {median(seq):.3f} | {rank(.90):.3f} | {rank(.95):.3f}"


def summarize(rows, lines):
    costs = {}
    lines.extend(["## Измерения по журналу", "",
                  "Пустые поля исключены только из соответствующей метрики. Время включает ошибки.",
                  "Тарифы из открытых источников применяются там, где API не вернул стоимость.", ""])
    for model in MODELS:
        subset = [r for r in rows if r["model"] == model]
        lines.extend([f"### {model}", "", "| Метрика | n | p50 | p90 | p95 |",
                      "|---|---:|---:|---:|---:|"])
        for label, field in [("Секунды", "seconds"), ("Вход", "input_tokens"), ("Выход", "output_tokens")]:
            lines.append(f"| {label} | {quantiles(r[field] for r in subset)} |")
        totals = [r["input_tokens"] + r["output_tokens"] for r in subset
                  if r["input_tokens"] is not None and r["output_tokens"] is not None]
        lines.extend([f"| Всего токенов | {quantiles(totals)} |", ""])
        for r in subset:
            if r["status"] != "solved" or price(r) is None or r["input_tokens"] is None or r["output_tokens"] is None:
                lines.append(f"- {r['case_id']} — {r['status']}, ошибка {r['error'] or '—'}, "
                             f"вход {r['input_tokens']}, выход {r['output_tokens']}, USD {price(r)}.")
        lines.append("")
        solved = sum(r["status"] == "solved" for r in subset)
        rejected = [r for r in subset if r.get("review") == "empty_question" and r["status"] == "solved"]
        prices = [price(r) for r in subset]
        total = sum(prices) if None not in prices else None
        if rejected:
            lines.append(f"Автоматическая проверка засчитала {solved} из {len(subset)}. "
                         "При просмотре ответов выявлены уточнения без текста, состоящие только из знака «?».")
            for row in rejected:
                lines.append(f"- `{row['case_id']}` — вопрос не сформулирован. Вызов учтён в расходах.")
            if total is not None:
                lines.append(f"По исходному правилу цена решения составила {total / solved:.8f} USD. "
                             "В итоговом расчёте исключаем эти ответы из числа решений.")
            lines.append("")
            solved -= len(rejected)
        estimated = sum(r["cost_usd"] is None and r["calls"] > 0 for r in subset)
        lines.append(f"Сумма из API получена для {len(subset) - estimated} из {len(subset)} запусков.")
        if estimated:
            lines.append(f"Для остальных {estimated} использована оценка по токенам при наличии данных.")
        lines.append("")
        costs[model] = (len(subset), solved, total, total / solved if solved and total is not None else None)
    lines.extend(["## Стоимость по журналу", "",
                  "| Модель | Запуски | Решено | Набор, USD | За решение, USD | 1000 решений, USD |",
                  "|---|---:|---:|---:|---:|---:|"])
    for model, (count, solved, total, unit) in costs.items():
        fmt = lambda value: "—" if value is None else f"{value:.8f}"
        lines.append(f"| {model} | {count} | {solved} | {fmt(total)} | {fmt(unit)} | "
                     f"{fmt(unit * PILOT if unit is not None else None)} |")
    lines.append("")
    sample = next((r for r in rows if price(r) is not None and r["calls"]), None)
    if sample:
        a, b, c, d = RATES[sample["model"]]
        read, write = sample["cache_read"] or 0, sample["cache_write"] or 0
        if sample["cost_usd"] is None:
            ordinary = sample["input_tokens"] - read - write
            formula = f"({ordinary} × {a} + {read} × {c} + {write} × {d or 0} + {sample['output_tokens']} × {b}) / 1 000 000"
        else:
            formula = "сумма из поля cost_usd"
        lines.extend([f"Пример {sample['case_id']} для {sample['model']} — {formula} = {price(sample):.8f} USD.", ""])
    ids = [{r["case_id"] for r in rows if r["model"] == m} for m in MODELS]
    valid = any(ids[0] == {c["case_id"] for c in cases(n)} for n in (8, 19))
    if not valid or ids[0] != ids[1] or len(rows) != 2 * len(ids[0]):
        lines.append("Набор неполный или содержит повторы. Сравнение моделей отложено.")
        return None
    if any(v[-1] is None for v in costs.values()):
        lines.append("Для сравнения не хватает данных о расходах или успешных запусках.")
        return None
    local = [r for r in rows if r["model"] == MODELS[1] and r["calls"]]
    if any(r["output_tokens"] is None or r["input_tokens"] is None for r in local):
        lines.append("Для оценки мощности нужны длины всех вызовов открытой модели.")
        return None
    return [costs[m][-1] for m in MODELS], mean(r["output_tokens"] for r in local), len(local) / costs[MODELS[1]][1]


def plot(rates, variable, capacity, crossings, dest, stress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6.4), layout="constrained")
    colors = ["#214fb3", "#00836c", "#b34517"]
    for i, model in enumerate(MODELS):
        ax.plot([0, capacity], [0, rates[i] * capacity], color=colors[i], lw=2.5, label=model + " · API")
    ax.plot([0, capacity], [FIXED, FIXED + variable * capacity], color=colors[2], lw=2.5,
            label="Свой M4 · GPT-OSS-20B")
    if stress:
        stressed_rates, stressed_var, stressed_cap = stress
        for i, unit in enumerate(stressed_rates):
            ax.plot([0, capacity], [0, unit * capacity], color=colors[i], ls=":", lw=2)
        ax.plot([0, stressed_cap], [FIXED, FIXED + stressed_var * stressed_cap],
                color=colors[2], ls=":", lw=2, marker="o", markevery=[1])
        ax.annotate(f"Предел при сбоях\n{stressed_cap:,}".replace(",", " "),
                    (stressed_cap, FIXED + stressed_var * stressed_cap), xytext=(12, 12),
                    textcoords="offset points", ha="left", color=colors[2])
        stress_x = FIXED / (stressed_rates[0] - stressed_var)
        if 0 < stress_x <= stressed_cap:
            ax.scatter(stress_x, stressed_rates[0] * stress_x, color=colors[0], zorder=5)
            ax.annotate(f"{stress_x:,.0f}".replace(",", " "), (stress_x, stressed_rates[0] * stress_x),
                        xytext=(-10, 10), textcoords="offset points", ha="right")
    for x, name in [(PILOT, "Пилот"), (capacity, "Предел")]:
        ax.axvline(x, color="#697484", linestyle="--", lw=1.2)
        ax.text(x, 1.015, f"{name} {x:,}".replace(",", " "), transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9)
    for i, x in enumerate(crossings):
        if x and x <= capacity:
            y = rates[i] * x
            ax.scatter(x, y, color=colors[i], zorder=5)
            ax.annotate(f"{x:,.0f}".replace(",", " "), (x, y), xytext=(-10, 10),
                        textcoords="offset points", ha="right")
    ax.set(title="Прогноз расходов · пунктир показывает длинные ответы и ошибки" if stress else "Расходы по журналу и прогноз сервера",
           xlabel="Решённые задачи за месяц", ylabel="Расходы за месяц, USD")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.21)
    ax.legend(loc="upper left", bbox_to_anchor=(0.10, 1 if stress else 0.89), frameon=False)
    if not stress and all(x is None or x > capacity for x in crossings):
        ax.text(0.5, 0.96, "До предела мощности оба API дешевле сервера",
                transform=ax.transAxes, ha="center", color="#3a4855")
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    forecast = not args.journal
    prefix = "forecast" if forecast else "results"
    lines = ["# Экономика проверки договора", ""]
    if forecast:
        chars = mean(len(SYSTEM) + len(prepare(c)[0]) for c in cases(19))
        inp, out = math.ceil(chars / 3), 200
        attempts = 1
        rates = [(inp * a + out * b) / 1e6 for a, b, _, _ in RATES.values()]
        lines.extend(["## Предварительный сценарий", "",
                      "Расчёт использует открытые цены и допущения. Фактических прогонов нового пайплайна по API пока нет.",
                      f"В 19 заданиях средняя длина двух сообщений составляет {chars:.1f} символа. "
                      f"Для сценария принято 3 символа на токен, то есть {inp} входных токенов после округления вверх. "
                      f"Ответ принят равным {out} токенам с учётом рассуждений. "
                      "Допущения о нагрузке включают один успешный вызов на задачу и отсутствие кэша.", "",
                      f"В прежнем прототипе 10 вызовов Sonnet стоили {sum(HISTORY)/1000:.3f} USD. "
                      f"Среднее {mean(HISTORY)/1000:.4f} USD за вызов даёт {mean(HISTORY):.2f} USD за 1000 вызовов. "
                      "Этот ориентир относится к полному договору и отчёту по 15 критериям.", ""])
    else:
        rows = [json.loads(line) for line in args.journal.read_text(encoding="utf-8").splitlines() if line.strip()]
        result = summarize(rows, lines)
        if result is None:
            (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
        rates, out, attempts = result
    seconds = (FIRST + out / SPEED) * attempts
    capacity = math.floor(HOURS * 3600 / PEAK / seconds)
    variable = (0.065 - 0.004) * POWER_PRICE * seconds / 3600
    crossings = [FIXED / (r - variable) if r > variable else None for r in rates]
    lines.extend(["## Бюджет на 1000 решений в месяц", "",
                  "| Вариант | Постоянные, USD/мес. | Переменные, USD/решение | Бюджет, USD | Полная цена, USD/решение |",
                  "|---|---:|---:|---:|---:|"])
    for name, fixed, unit in zip((*MODELS, "Свой M4"), (0, 0, FIXED), (*rates, variable)):
        budget = fixed + unit * PILOT
        lines.append(f"| {name} | {fixed:.4f} | {unit:.8f} | {budget:.4f} | {budget/PILOT:.8f} |")
    lines.extend(["", "## Мощность и пересечения", "",
                  f"Среднее время собственного сервера — {seconds:.2f} с на решение при {attempts:.3f} вызова на решение. "
                  f"Предел при {HOURS} часах работы и коэффициенте пика {PEAK} — {capacity} решений в месяц.", ""])
    for idx in (1, 0):
        x = crossings[idx]
        if x is None:
            msg = "у сервера выше или равны переменные затраты, пересечения нет"
        elif x > capacity:
            msg = f"расчётное пересечение при {x:.0f} решениях лежит за пределом мощности"
        else:
            msg = f"равенство при {x:.1f}, сервер дешевле при {math.floor(x)+1}–{capacity} решениях"
        lines.append(f"- {MODELS[idx]} — {msg}.")
    winner = min(range(2), key=rates.__getitem__)
    if PILOT <= capacity and FIXED + variable * PILOT < rates[winner] * PILOT:
        choice = "свой сервер"
    else:
        choice = MODELS[winner] + " через API"
    if not forecast:
        lines.extend(["", "## Время ожидания и выбор", ""])
        for model in MODELS:
            durations = sorted(r["seconds"] for r in rows if r["model"] == model)
            lines.append(f"- {model} — медиана {median(durations):.2f} с, "
                         f"p95 {durations[math.ceil(0.95 * len(durations)) - 1]:.2f} с.")
        if any(r.get("review") == "empty_question" for r in rows):
            lines.append("Для пилота с обязательным уточнением при нехватке данных выбираем Sonnet через API. "
                         "GPT-OSS стоит дешевле и отвечает быстрее, но дважды вернул пустой вопрос. "
                         "Перед переходом на него нужно проверить, что сотрудник получает содержательное уточнение.")
        lines.extend(["", f"При {capacity} решениях в месяц сервер стоит {FIXED + capacity*variable:.2f} USD, "
                      f"Sonnet — {rates[0]*capacity:.2f} USD, GPT-OSS — {rates[1]*capacity:.2f} USD."])
    lines.extend(["", f"Самый дешёвый API в расчёте — {MODELS[winner]}. "
                  f"При 1000 решениях выбор по стоимости — {choice}.",
                  f"При предельной нагрузке сервер сравняется с самым дешёвым API при цене "
                  f"{(FIXED / capacity + variable):.7f} USD за решение. "
                  "При меньшей цене API выгоднее во всём диапазоне мощности.",
                  "", f"![Стоимость по нагрузке]({prefix}.png)", "",
                  "Методика, источники и допущения приведены в [описании](CHECKPOINT3.md)."])
    stress = None
    if forecast:
        # A sensitivity check, not an observed model failure rate.
        longer = 400
        attempts_stress = 1 / 0.9
        stress_rates = [(inp * a + longer * b) * attempts_stress / 1e6 for a, b, _, _ in RATES.values()]
        stress_time = (FIRST + longer / SPEED) * attempts_stress
        stress_capacity = math.floor(HOURS * 3600 / PEAK / stress_time)
        stress_var = (0.065 - 0.004) * POWER_PRICE * stress_time / 3600
        stress = (stress_rates, stress_var, stress_capacity)
        stress_x = FIXED / (stress_rates[0] - stress_var)
        lines.extend(["", "## Чувствительность прогноза", "",
                      "Пунктир показывает условный сценарий с 400 выходными токенами и 10% оплаченных неудач. "
                      "На каждые 9 решений приходится 10 вызовов. Это допущение для проверки бюджета.",
                      f"При 1000 решениях Sonnet стоит {stress_rates[0]*PILOT:.2f} USD, GPT-OSS — "
                      f"{stress_rates[1]*PILOT:.2f} USD, собственный сервер — {FIXED+stress_var*PILOT:.2f} USD. "
                      f"Предел сервера снижается до {stress_capacity} решений. "
                      f"Сервер дешевле Sonnet при {math.floor(stress_x) + 1}–{stress_capacity} решениях. "
                      "В этом диапазоне GPT-OSS через API остаётся дешевле собственного сервера."])
    plot(rates, variable, capacity, crossings, HERE / f"{prefix}.png", stress)
    (HERE / f"{prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
