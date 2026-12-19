"""Deterministic, local retrieval of contract passages for a user request.

This module only assembles evidence candidates. It does not decide whether a
condition is legally sufficient or absent from the source document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Criterion:
    id: str
    name: str
    query_aliases: tuple[str, ...]
    evidence_terms: tuple[tuple[str, int], ...]
    minimum_score: float = 2.0


# Aliases are intentionally explicit. Unknown requests ask for clarification
# instead of silently turning into a full-document search.
CRITERIA: tuple[Criterion, ...] = (
    Criterion("parties", "Стороны договора",
              ("стороны", "сторона договора", "контрагенты", "поставщик*", "покупатель*"),
              (("поставщик*", 4), ("покупатель*", 4), ("продавец*", 3), ("именуем*", 1))),
    Criterion("subject", "Предмет договора",
              ("предмет договора", "предмет поставки", "предмет", "что поставляют"),
              (("предмет договора", 5), ("предмет поставки", 5), ("поставляет*", 3),
               ("передает*", 2), ("передает товар", 4), ("обязуется постав*", 4))),
    Criterion("nomenclature", "Номенклатура или спецификация",
              ("номенклатур*", "спецификац*", "ассортимент*", "перечень товар*"),
              (("спецификац*", 5), ("номенклатур*", 4), ("ассортимент*", 4),
               ("перечень товар*", 3), ("наименование товар*", 4),
               ("позиции", 2), ("предмет поставки", 3))),
    Criterion("quantity", "Количество и единицы измерения",
              ("количеств*", "объем* товара", "объем* поставки", "единиц* измерения", "сколько товара"),
              (("количеств*", 5), ("кол во", 4), ("единиц измерения", 5),
               ("ед изм", 4), ("пачк*", 3),
               ("пачек", 3), ("лист*", 2), ("штук", 3), ("шт", 2), ("кг", 2), ("тонн*", 2))),
    Criterion("price", "Цена и валюта",
              ("цен*", "стоимост*", "валют*", "цен* договора", "цен* товара",
               "сумма договора", "ндс", "налог на добавленную стоимость"),
              (("цен*", 4), ("стоимост*", 4), ("руб*", 3), ("валют*", 3),
               ("итогов* сумм*", 2), ("ндс", 3), ("налог* добавленн* стоимост*", 3))),
    Criterion("payment", "Условия и сроки оплаты",
              ("условия оплат*", "срок* оплат*", "оплат*", "платеж*", "аванс*", "предоплат*", "рассрочк*"),
              (("оплат*", 5), ("оплач*", 5), ("платеж*", 4), ("аванс*", 4), ("предоплат*", 5),
               ("выплачив*", 3), ("перечисля*", 3), ("рассрочк*", 3),
               ("безналичн* расчет*", 4), ("срок* перечислен*", 3))),
    Criterion("delivery_schedule", "Срок или график поставки",
              ("срок* поставк*", "график поставк*", "дат* поставк*", "когда поставят",
               "когда доставят", "срок* доставк*", "дат* отгрузк*", "срок* отгрузк*",
               "поставка до", "срок передачи товара", "срок* заказ*", "срок* выполнен* заказ*"),
              (("срок поставки", 5), ("сроки поставки", 5), ("график поставки", 5),
               ("дата поставки", 5), ("поставка до", 4), ("поставить до", 4),
               ("срок доставк*", 4), ("поставк* производ*", 4),
               ("постав* товар* в течение", 4), ("поставщик* постав* в течение", 4),
               ("передач* товар* до", 4), ("дат* отгрузк*", 4),
               ("срок* и услов* поставк*", 5), ("порядок и срок* поставк*", 5),
               ("выполн* до", 3), ("выполн* заказ* до", 5), ("исполн* заказ* до", 5))),
    Criterion("delivery_place", "Место и условия доставки",
              ("адрес* доставк*", "адрес* поставк*", "мест* доставк*", "мест* поставк*", "куда доставить",
               "условия доставк*", "условия поставк*", "доставк*", "за чей счет доставк*",
               "за чей счет организуется доставка", "кто доставляет", "расходы на доставку",
               "способ доставки", "место разгрузки",
               "пункт назначения", "самовывоз"),
              (("адрес*", 5), ("место поставки", 5), ("место доставки", 5),
               ("пункт разгрузки", 5), ("пункт поставки", 5), ("местонахожд*", 4),
               ("месту нахожд*", 4), ("склад*", 3), ("терминал*", 3),
               ("улиц*", 3), ("город*", 2), ("проспект*", 3), ("переул*", 3),
               ("за свой счет поставщик*", 5), ("силами и средствами поставщик*", 4),
               ("доставка включен* в стоимост*", 3))),
    Criterion("acceptance", "Порядок передачи и приёмки",
              ("приемк*", "передач* товар*", "порядок передач*", "приемка товара",
               "как принимается", "срок* приемк*", "проверка при получении"),
              (("приемк*", 5), ("передач товар*", 5), ("принима*", 4), ("накладн*", 2),
               ("акт* приема передач*", 4), ("по количеств* качеств*", 3))),
    Criterion("quality_documents", "Качество и сопроводительные документы",
              ("качеств*", "документ* о качеств*", "сертификат*", "сопроводительн* документ*",
               "гаранти*", "срок годности", "срок службы"),
              (("качеств*", 4), ("сертификат*", 5), ("паспорт качеств*", 5),
               ("документ* качеств*", 5), ("сопроводительн*", 3),
               ("гарантийн*", 4), ("срок годности", 4), ("срок службы", 3))),
    Criterion("packaging", "Упаковка и маркировка",
              ("упаковк*", "маркировк*", "тара"),
              (("упаковк*", 5), ("маркировк*", 5), ("тар*", 2))),
    Criterion("claims", "Недостатки и претензии",
              ("недостатк*", "претензи*", "дефект*", "порядок предъявления претензий",
               "брак товара", "недопоставк*", "замена товара", "устранение дефектов"),
              (("недостатк*", 5), ("претензи*", 5), ("дефект*", 5), ("несоответств*", 2),
               ("недопоставк*", 4), ("замен* товар*", 3), ("возврат* товар*", 3))),
    Criterion("liability", "Ответственность и неустойка",
              ("ответственност*", "неустойк*", "штраф*", "пен*"),
              (("ответственност*", 5), ("неустойк*", 6), ("штраф*", 5), ("пени", 5), ("пеня", 5))),
    Criterion("term", "Срок действия, изменение или прекращение",
              ("срок действия", "расторжен*", "изменен* договор*", "прекращен* договор*",
               "пролонгац*", "продлен* договор*", "односторонн* отказ*"),
              (("срок действия", 5), ("действует до", 4), ("расторжен*", 5),
               ("изменен* договор*", 4), ("прекращен*", 4), ("пролонгац*", 4),
               ("продлен* договор*", 4), ("односторонн* отказ*", 4))),
    Criterion("requisites_signatures", "Реквизиты и подписи",
              ("реквизит*", "подпис*", "инн", "огрн", "кпп", "бик", "банковск* реквизит*"),
              (("реквизит*", 5), ("подпис*", 5), ("инн", 3), ("огрн", 3),
               ("кпп", 3), ("бик", 3), ("банковск* реквизит*", 6), ("расчетн* счет*", 5),
               ("уполномоченн* представител*", 3), ("печать", 3))),
)

CRITERION_BY_ID = {criterion.id: criterion for criterion in CRITERIA}
ALL_CRITERION_IDS = tuple(criterion.id for criterion in CRITERIA)
_GENERIC_EXACT = {
    "проверь договор", "проверьте договор", "проверить договор",
    "проанализируй договор", "проведи анализ договора",
    "проверь весь договор", "проверь договор полностью",
    "проверь договор по всем критериям", "полная проверка договора",
    "проверь все условия договора", "проверь все пункты договора",
}
_FULL_SCOPE_MARKERS = ("весь договор", "весь документ", "все критерии", "все условия договора", "все пункты договора")
_ACTION_MARKERS = ("проверь", "проверить", "проанализируй", "анализ", "проведи")


def _normalize(value: str) -> str:
    value = re.sub(r"(?<=[а-яё])[-\u2010\u2011]\s*\n\s*(?=[а-яё])", "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?<=[а-яё])[-\u2010\u2011]\s+(?=[а-яё])", "", value, flags=re.IGNORECASE)
    value = value.casefold().replace("ё", "е")
    return " ".join(re.findall(r"[a-zа-я0-9]+", value))


def _term_count(normalized_text: str, term: str) -> int:
    """Count a phrase or a token prefix; '*' is the only wildcard."""
    raw_patterns = re.findall(r"[a-zа-я0-9]+\*?", term.casefold().replace("ё", "е"))
    if not raw_patterns:
        return 0
    patterns = [(part[:-1], True) if part.endswith("*") else (part, False) for part in raw_patterns]
    tokens = normalized_text.split()
    width = len(patterns)
    count = 0
    for index in range(len(tokens) - width + 1):
        candidate = tokens[index:index + width]
        if all(
            token.startswith(pattern) if is_prefix else token == pattern
            for token, (pattern, is_prefix) in zip(candidate, patterns)
        ):
            count += 1
    return count


def _query_criteria(query: str) -> tuple[list[Criterion], bool]:
    normalized = _normalize(query)
    if not normalized:
        return [], True
    if normalized in _GENERIC_EXACT or (
        any(marker in normalized for marker in _FULL_SCOPE_MARKERS)
        and any(marker in normalized for marker in _ACTION_MARKERS)
    ):
        return list(CRITERIA), False

    selected = []
    for criterion in CRITERIA:
        if any(_term_count(normalized, alias) for alias in criterion.query_aliases):
            selected.append(criterion)
    return selected, not selected


def _address_focused_query(query: str) -> bool:
    normalized = _normalize(query)
    address_markers = (
        "адрес*", "мест* доставк*", "мест* поставк*", "куда доставить", "куда привезти",
        "мест* разгрузк*", "пункт назначения", "где получать",
    )
    return any(_term_count(normalized, marker) for marker in address_markers)


def _is_delivery_address_candidate(chunk: dict[str, Any]) -> bool:
    combined = _normalize(f"{chunk.get('section', '')} {chunk['text']}")
    location_markers = (
        "адрес*", "место поставки", "место доставки", "пункт разгрузки", "пункт поставки",
        "пункт назначения", "склад*", "терминал*", "улиц*", "город*", "проспект*",
        "переул*", "индекс*", "посел*", "по адресу",
    )
    delivery_markers = ("поставк*", "доставк*", "доставля*", "разгрузк*", "получен*")
    has_location = any(_term_count(combined, marker) for marker in location_markers)
    has_delivery_context = any(_term_count(combined, marker) for marker in delivery_markers)
    return has_location and has_delivery_context


def _is_section_heading(line: str) -> bool:
    if len(line) > 180:
        return False
    letters = [char for char in line if char.isalpha()]
    if len(letters) >= 4 and sum(char.isupper() for char in letters) / len(letters) >= 0.8:
        return True

    # Also retain short title-case headings such as "4. Сроки поставки".
    # Avoid treating numbered clauses with a date or an action verb as headings.
    title = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s+", "", line)
    normalized = _normalize(title)
    if re.search(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}|\b\d+\b", title):
        return False
    heading_starts = (
        "срок", "порядок", "услов", "цена", "предмет", "качеств", "прием",
        "ответственност", "поставк", "доставк", "упаковк", "обязанност", "права",
    )
    action_terms = (
        "обязан", "осуществляет", "осуществляется", "производит", "производится",
        "выполняет", "выполняется", "выполнить", "исполняет", "исполняется",
        "исполнить", "составляет", "устанавливает", "устанавливается", "включена",
        "включен", "включается", "оплачивает", "оплачивается", "поставляет",
        "поставляется", "передает", "передается", "является",
    )
    return (
        len(title) <= 100
        and len(normalized.split()) <= 12
        and not re.search(r"[.!?]$", title)
        and any(normalized.split()[0].startswith(term) for term in heading_starts if normalized.split())
        and not any(_term_count(normalized, term) for term in action_terms)
    )


def _is_clause_start(line: str) -> bool:
    return bool(re.match(r"^\s*(?:\d+(?:\.\d+){0,4}[.)]?\s+|[-•●▪]\s+|[а-яa-z]\)\s+)", line, re.IGNORECASE))


def _split_long_fragment(fragment: str, max_chunk_chars: int, overlap_chars: int) -> list[str]:
    pieces = []
    start = 0
    while start < len(fragment):
        end = min(start + max_chunk_chars, len(fragment))
        if end < len(fragment):
            minimum = start + int(max_chunk_chars * 0.65)
            sentence_break = max(fragment.rfind(mark, minimum, end) for mark in ".!?;")
            if sentence_break >= minimum:
                end = sentence_break + 1
            else:
                word_break = fragment.rfind(" ", minimum, end)
                if word_break >= minimum:
                    end = word_break
        piece = fragment[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(fragment):
            break
        start = max(start + 1, end - overlap_chars)
    return pieces


def _make_chunks(text: str, max_chunk_chars: int, overlap_chars: int) -> list[dict[str, Any]]:
    if not isinstance(text, str):
        raise TypeError("document_text должен быть строкой")
    if max_chunk_chars < 100:
        raise ValueError("max_chunk_chars должен быть не меньше 100")
    if overlap_chars < 0 or overlap_chars >= max_chunk_chars:
        raise ValueError("overlap_chars должен быть от 0 до max_chunk_chars - 1")

    # PDF extraction often wraps one clause across several lines. Join those
    # lines, but keep clause starts, headings, tables, and sentence boundaries.
    logical_fragments: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_start = 0
    section = ""
    table_header = ""

    def flush(end_line: int) -> None:
        nonlocal current_lines, current_start
        if current_lines:
            logical_fragments.append({
                "text": " ".join(current_lines),
                "line_start": current_start,
                "line_end": end_line,
                "section": section,
            })
            current_lines = []
            current_start = 0

    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            flush(line_number - 1)
            table_header = ""
            continue
        is_table_row = "|" in line or "\t" in line
        if not is_table_row and _is_section_heading(line):
            flush(line_number - 1)
            section = line
            table_header = ""
            continue
        starts_new = bool(current_lines) and (
            is_table_row
            or _is_clause_start(line)
            or line[:1].isupper()
            or current_lines[-1].rstrip().endswith((".", "!", "?", ";"))
        )
        if starts_new:
            flush(line_number - 1)
        if is_table_row:
            current_start = line_number
            normalized_row = _normalize(line)
            header_terms = (
                "наименован*", "номенклатур*", "ассортимент*", "количеств*", "кол во",
                "ед изм", "цен*", "стоимост*", "сумм*", "единиц измерения",
            )
            is_header = any(_term_count(normalized_row, term) for term in header_terms)
            header_for_row = "" if is_header else table_header
            logical_fragments.append({
                "text": line,
                "line_start": line_number,
                "line_end": line_number,
                "section": section,
                "table_header": header_for_row,
            })
            if is_header:
                table_header = line
            continue
        table_header = ""
        if not current_lines:
            current_start = line_number
        current_lines.append(line)
    flush(len(text.splitlines()))

    chunks = []
    for fragment_number, fragment in enumerate(logical_fragments, 1):
        source_text = fragment["text"]
        if len(source_text) <= max_chunk_chars:
            pieces = [source_text]
        else:
            pieces = _split_long_fragment(source_text, max_chunk_chars, overlap_chars)
        for part_number, piece in enumerate(pieces, 1):
            chunk_id = f"F{fragment_number:04d}"
            if len(pieces) > 1:
                chunk_id += f".{part_number}"
            chunks.append({
                "chunk_id": chunk_id,
                "source": f"фрагмент документа {fragment_number}, строки {fragment['line_start']}–{fragment['line_end']}",
                "line_start": fragment["line_start"],
                "line_end": fragment["line_end"],
                "section": fragment["section"],
                "table_header": fragment.get("table_header", ""),
                "text": piece,
            })
    return chunks


def _score(text: str, criterion: Criterion) -> float:
    normalized = _normalize(text)
    score = 0.0
    for term, weight in criterion.evidence_terms:
        count = _term_count(normalized, term)
        if count:
            score += weight + min(count - 1, 2) * 0.25
    return score


def build_context(
    document_text: str,
    user_request: str,
    *,
    top_k_per_criterion: int = 5,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 120,
) -> dict[str, Any]:
    """Return ranked text evidence for criteria inferred from a user request.

    A missing candidate only means that this lexical search did not find a
    matching passage. It must not be interpreted as proof that a clause is
    absent from the original document.
    """
    if not isinstance(user_request, str):
        raise TypeError("user_request должен быть строкой")
    if not isinstance(top_k_per_criterion, int) or isinstance(top_k_per_criterion, bool) or top_k_per_criterion < 1:
        raise ValueError("top_k_per_criterion должен быть положительным целым числом")

    selected, needs_clarification = _query_criteria(user_request)
    address_focus = _address_focused_query(user_request)
    chunks = _make_chunks(document_text, max_chunk_chars, overlap_chars)
    evidence_by_criterion = []
    for criterion in selected:
        candidates = []
        for chunk in chunks:
            if criterion.id == "delivery_place" and address_focus and not _is_delivery_address_candidate(chunk):
                continue
            score = _score(
                f"{chunk.get('section', '')} {chunk.get('table_header', '')} {chunk['text']}",
                criterion,
            )
            if score >= criterion.minimum_score:
                candidates.append({**chunk, "score": round(score, 2)})
        candidates.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        chosen = candidates[:top_k_per_criterion]
        evidence_by_criterion.append({
            "criterion_id": criterion.id,
            "criterion": criterion.name,
            "status": "candidates_found" if chosen else "no_candidates",
            "evidence": chosen,
        })

    if needs_clarification:
        status = "clarification_needed"
        context_text = "Запрос не сопоставлен с критериями. Уточните, какие условия договора проверить."
    else:
        has_evidence = any(item["evidence"] for item in evidence_by_criterion)
        status = "context_ready" if has_evidence else "no_evidence_found"
        sections = []
        for item in evidence_by_criterion:
            if item["evidence"]:
                lines = [f"[{item['criterion']}] "]
                lines.extend(
                    f"[{evidence['chunk_id']}; строки {evidence['line_start']}–{evidence['line_end']}] "
                    f"{'Раздел: ' + evidence['section'] + '. ' if evidence['section'] else ''}"
                    f"{'Заголовок таблицы: ' + evidence['table_header'] + '. ' if evidence['table_header'] else ''}"
                    f"{evidence['text']}"
                    for evidence in item["evidence"]
                )
                sections.append("\n".join(lines))
            else:
                sections.append(
                    f"[{item['criterion']}] Подходящие фрагменты не найдены поиском; "
                    "это не доказывает отсутствие условия в оригинале."
                )
        context_text = "\n\n".join(sections)

    return {
        "query": user_request,
        "status": status,
        "needs_clarification": needs_clarification,
        "selected_criteria": [criterion.id for criterion in selected],
        "evidence_by_criterion": evidence_by_criterion,
        "context_text": context_text,
    }

