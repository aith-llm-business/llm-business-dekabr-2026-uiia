"""Evaluate context retrieval on synthetic and public template excerpts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from context_builder import build_context


HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "context_eval_cases.json"
PUBLIC_CASES_PATH = HERE / "context_eval_public.json"
K = 5


def load_public_cases() -> tuple[dict, list[dict]]:
    bundle = json.loads(PUBLIC_CASES_PATH.read_text(encoding="utf-8"))
    cases = [
        {**query, "document": bundle["document"]}
        for query in bundle["queries"]
    ]
    return bundle, cases


def format_ratio(hits: int, total: int) -> str:
    if not total:
        return "не рассчитывается (нет наблюдений)"
    return f"{hits}/{total} ({hits / total:.1%})"


def evaluate(cases: list[dict], dataset_name: str = "Набор") -> tuple[str, bool]:
    total_gold = 0
    total_hits = 0
    returned_candidates = 0
    candidate_hits = 0
    exact_queries = 0
    empty_total = 0
    empty_hits = 0
    passing_cases = 0
    report_lines = [
        f"## {dataset_name}",
        "",
        f"Проверено {len(cases)} запросов с лимитом {K} фрагментов на критерий.",
        "",
        "### Метрики",
        "",
    ]
    per_case = []
    for case in cases:
        document = "\n".join(case["document"])
        actual = build_context(document, case["request"], top_k_per_criterion=K)
        expected_criteria = case["expected_criteria"]
        exact = actual["selected_criteria"] == expected_criteria
        exact_queries += int(exact)
        passed = exact and actual["needs_clarification"] == case["expected_clarification"]
        actual_by_id = {item["criterion_id"]: item for item in actual["evidence_by_criterion"]}
        detail_lines = []

        # Candidate precision is computed only for criteria with explicit
        # positive or negative labels in the case.
        annotated_criteria = set(case["expected_evidence"]) | set(case["expected_empty"])
        for criterion_id in annotated_criteria:
            observed = actual_by_id.get(criterion_id, {}).get("evidence", [])
            gold = set(case["expected_evidence"].get(criterion_id, []))
            returned_candidates += len(observed)
            candidate_hits += sum(item["chunk_id"] in gold for item in observed)

        for criterion_id, expected_ids in case["expected_evidence"].items():
            observed = [item["chunk_id"] for item in actual_by_id.get(criterion_id, {}).get("evidence", [])]
            hit_count = len(set(expected_ids) & set(observed))
            total_gold += len(expected_ids)
            total_hits += hit_count
            passed = passed and hit_count == len(expected_ids)
            extras = sorted(set(observed) - set(expected_ids))
            extra_note = f", лишние {extras}" if extras else ""
            detail_lines.append(
                f"  - `{criterion_id}`. Эталон {expected_ids}, выдача {observed}, "
                f"попадания {hit_count}/{len(expected_ids)}{extra_note}."
            )

        for criterion_id in case["expected_empty"]:
            empty_total += 1
            observed = actual_by_id.get(criterion_id, {}).get("evidence", [])
            empty_ok = criterion_id in actual_by_id and not observed
            empty_hits += int(empty_ok)
            passed = passed and empty_ok
            outcome = f"получено {len(observed)}" if criterion_id in actual_by_id else "критерий не выбран"
            detail_lines.append(
                f"  - `{criterion_id}`. Ожидалась пустая выдача, {outcome}."
            )

        if not case["expected_evidence"] and not case["expected_empty"]:
            detail_lines.append("  - Для этого запроса проверяется выбор критериев и необходимость уточнения.")
        if passed:
            passing_cases += 1
        per_case.append((case, actual, passed, detail_lines))

    all_passed = passing_cases == len(cases)
    report_lines.extend([
        f"- **Recall@{K}** — {format_ratio(total_hits, total_gold)}.",
        f"- **Точность выдачи по размеченным критериям** — {format_ratio(candidate_hits, returned_candidates)}.",
        f"- **Точное сопоставление запросов с критериями** — {format_ratio(exact_queries, len(cases))}.",
        f"- **Корректная пустая выдача** — {format_ratio(empty_hits, empty_total)}.",
        f"- **Пройдено сценариев** — {passing_cases}/{len(cases)}.",
        "",
        "### Результаты по запросам",
        "",
    ])
    for case, actual, passed, details in per_case:
        report_lines.append(f"- **{case['case_id']} — {'PASS' if passed else 'FAIL'}.** {case['description']}")
        report_lines.append(f"  Запрос «{case['request']}». Статус `{actual['status']}`.")
        report_lines.append(
            f"  Ожидаемые критерии `{case['expected_criteria']}`, "
            f"выбранные критерии `{actual['selected_criteria']}`."
        )
        if case["expected_clarification"] or actual["needs_clarification"]:
            report_lines.append(
                f"  Уточнение запроса — эталон `{case['expected_clarification']}`, "
                f"факт `{actual['needs_clarification']}`."
            )
        report_lines.extend(details)
    return "\n".join(report_lines), all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценить поиск фрагментов для контекста без вызова LLM/API.")
    parser.add_argument("--output", type=Path, help="Сохранить Markdown-отчёт по указанному пути")
    args = parser.parse_args()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    public_bundle, public_cases = load_public_cases()
    synthetic_report, synthetic_passed = evaluate(cases, f"Синтетический набор (`{CASES_PATH.name}`)")
    public_report, public_passed = evaluate(public_cases, f"Публичный образец (`{PUBLIC_CASES_PATH.name}`)")
    report = "\n\n".join([
        "# Оценка сборки контекста\n\n"
        "Проверялись выбор критериев и поиск фрагментов в готовых текстах. Замер выполнен локально без вызова LLM.\n\n"
        "Recall@5 показывает долю эталонных фрагментов в выдаче. Точность выдачи показывает долю совпадений "
        "с эталоном среди фактически выданных кандидатов по размеченным критериям.",
        synthetic_report,
        public_report,
        "## Вывод и границы оценки\n\n"
        "Замер относится к размеченным текстам. Публичный набор содержит только два адаптированных фрагмента "
        f"одного образца. [{public_bundle['source_title']}]({public_bundle['source_url']})\n\n"
        "Примеры пропусков и ложных кандидатов при отдельной проверке описаны в [CHECKPOINT2.md](CHECKPOINT2.md).",
    ]) + "\n"
    all_passed = synthetic_passed and public_passed
    if args.output:
        target = args.output if args.output.is_absolute() else HERE / args.output
        target.write_text(report, encoding="utf-8")
        print(f"Отчёт сохранён: {target}")
    else:
        print(report)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
