import json
import unittest
from pathlib import Path

from context_builder import CRITERIA, build_context


HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "context_eval_cases.json").read_text(encoding="utf-8"))


class ContextBuilderTests(unittest.TestCase):
    def test_curated_evaluation_cases_match_their_goldens(self):
        failures = []
        for case in CASES:
            document = "\n".join(case["document"])
            result = build_context(document, case["request"], top_k_per_criterion=5)
            if result["selected_criteria"] != case["expected_criteria"]:
                failures.append(f"{case['case_id']}: selected criteria mismatch")
            if result["needs_clarification"] != case["expected_clarification"]:
                failures.append(f"{case['case_id']}: clarification mismatch")

            by_id = {item["criterion_id"]: item for item in result["evidence_by_criterion"]}
            for criterion_id, expected_ids in case["expected_evidence"].items():
                observed = {item["chunk_id"] for item in by_id.get(criterion_id, {}).get("evidence", [])}
                missing = set(expected_ids) - observed
                if missing:
                    failures.append(f"{case['case_id']}: missing {criterion_id} passages {sorted(missing)}")
            for criterion_id in case["expected_empty"]:
                observed = by_id.get(criterion_id, {}).get("evidence", [])
                if observed:
                    failures.append(f"{case['case_id']}: expected no {criterion_id} candidates")

        self.assertEqual([], failures, "\n".join(failures))

    def test_public_template_excerpts_match_their_goldens(self):
        bundle = json.loads((HERE / "context_eval_public.json").read_text(encoding="utf-8"))
        document = "\n".join(bundle["document"])
        failures = []
        for case in bundle["queries"]:
            result = build_context(document, case["request"], top_k_per_criterion=5)
            if result["selected_criteria"] != case["expected_criteria"]:
                failures.append(f"{case['case_id']}: selected criteria mismatch")
            by_id = {item["criterion_id"]: item for item in result["evidence_by_criterion"]}
            for criterion_id, expected_ids in case["expected_evidence"].items():
                observed = {item["chunk_id"] for item in by_id.get(criterion_id, {}).get("evidence", [])}
                missing = set(expected_ids) - observed
                if missing:
                    failures.append(f"{case['case_id']}: missing {criterion_id} passages {sorted(missing)}")
            for criterion_id in case["expected_empty"]:
                if by_id.get(criterion_id, {}).get("evidence"):
                    failures.append(f"{case['case_id']}: expected no {criterion_id} candidates")
        self.assertEqual([], failures, "\n".join(failures))

    def test_unknown_request_asks_for_clarification(self):
        result = build_context("ИНН 7700000000", "Проверь доверенность")
        self.assertTrue(result["needs_clarification"])
        self.assertEqual([], result["selected_criteria"])
        self.assertEqual("clarification_needed", result["status"])

        vague = build_context("Товар передается по спецификации.", "Проверь товар")
        self.assertTrue(vague["needs_clarification"])

    def test_delivery_cost_is_not_a_place_candidate(self):
        result = build_context("Доставка включена в стоимость товара.", "Проверь адрес доставки")
        delivery = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "delivery_place")
        self.assertEqual([], delivery["evidence"])

    def test_no_candidates_do_not_claim_condition_is_absent(self):
        result = build_context("Срок поставки — 20 дней.", "Проверь адрес доставки")
        self.assertIn("не доказывает отсутствие", result["context_text"])

    def test_long_fragment_tail_is_searchable(self):
        document = ("нейтральный текст " * 100) + "Цена договора составляет 500 рублей."
        result = build_context(document, "Проверь цену", max_chunk_chars=400, overlap_chars=40)
        evidence = result["evidence_by_criterion"][0]["evidence"]
        self.assertTrue(any("Цена договора" in item["text"] for item in evidence))

    def test_wrapped_clause_joins_lines_and_keeps_source_line_numbers(self):
        document = "5. ПОРЯДОК ПОСТАВКИ\n4.1 Поставщик обязуется поставить товар в течение\nтрех рабочих дней со дня подписания договора."
        result = build_context(document, "Проверь сроки поставки")
        evidence = result["evidence_by_criterion"][0]["evidence"]
        self.assertTrue(any("трех рабочих дней" in item["text"] for item in evidence))
        self.assertTrue(any(item["line_start"] == 2 and item["line_end"] == 3 for item in evidence))
        self.assertIn("Раздел: 5. ПОРЯДОК ПОСТАВКИ", result["context_text"])

    def test_generic_completion_deadline_is_found_through_section_heading(self):
        document = "4. Сроки поставки\n4.1 Выполнить заказ до 25.12.26."
        result = build_context(document, "Проверь срок поставки")
        schedule = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "delivery_schedule")
        self.assertTrue(any("Выполнить заказ до 25.12.26" in item["text"] for item in schedule["evidence"]))
        self.assertIn("Сроки поставки", result["context_text"])

    def test_order_deadline_is_found_without_a_section_heading(self):
        result = build_context(
            "Поставщик обязан выполнить заказ до 25.12.26.",
            "Проверь срок заказа",
        )
        schedule = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "delivery_schedule")
        self.assertEqual("F0001", schedule["evidence"][0]["chunk_id"])

    def test_delivery_address_request_does_not_match_supplier_requisites(self):
        document = "Адрес Поставщика: г. Москва, ул. Садовая, дом 5.\nПоставщик доставляет товар по согласованному адресу."
        result = build_context(document, "Проверь адрес доставки")
        delivery = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "delivery_place")
        self.assertFalse(any("Адрес Поставщика" in item["text"] for item in delivery["evidence"]))

    def test_wrapped_hyphen_in_address_is_searchable(self):
        document = "Адрес доставки: г. Пен-\nзенская обл., ул. Ленина, дом 7."
        result = build_context(document, "Проверь адреса доставки")
        delivery = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "delivery_place")
        self.assertEqual("context_ready", result["status"])
        self.assertTrue(delivery["evidence"])

    def test_table_data_row_keeps_its_column_header(self):
        document = "Наименование товара | Ед. изм. | Кол-во\nБумага А4 | пачка | 100"
        result = build_context(document, "Проверь количество")
        quantity = next(item for item in result["evidence_by_criterion"] if item["criterion_id"] == "quantity")
        data_row = next(item for item in quantity["evidence"] if item["chunk_id"] == "F0002")
        self.assertIn("Кол-во", data_row["table_header"])
        self.assertIn("Заголовок таблицы", result["context_text"])

    def test_input_limits_are_checked(self):
        with self.assertRaises(ValueError):
            build_context("text", "цена", top_k_per_criterion=0)
        with self.assertRaises(ValueError):
            build_context("text", "цена", max_chunk_chars=99)
        with self.assertRaises(ValueError):
            build_context("text", "цена", max_chunk_chars=100, overlap_chars=100)
        with self.assertRaises(TypeError):
            build_context(b"text", "цена")

    def test_criterion_ids_are_unique_and_stable(self):
        ids = [criterion.id for criterion in CRITERIA]
        self.assertEqual(15, len(ids))
        self.assertEqual(len(ids), len(set(ids)))
        result = build_context("Цена: 100 рублей.", "Проверь договор")
        self.assertEqual(ids, result["selected_criteria"])

    def test_same_input_returns_same_ranked_context(self):
        text = "Оплата в течение 10 дней.\nОплата через 20 дней."
        first = build_context(text, "Проверь условия оплаты")
        second = build_context(text, "Проверь условия оплаты")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
