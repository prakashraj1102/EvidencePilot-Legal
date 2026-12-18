"""Structure-aware chunking for legal documents.

The source ``text`` of each output segment is always an exact contiguous slice
of the normalized PDF page. Table ``embedding_text`` renders each value beside
its column label so dense/BM25 retrieval cannot lose header-to-value meaning.
Oversized rows are divided only between cells. Source offsets always refer to
the exact source slice; table-header offsets are recorded separately.
"""
from __future__ import annotations

import re
from typing import Any, Callable


_HEADING_MARKDOWN = re.compile(r"^\s{0,3}#{1,6}\s*\S")
_TABLE_SEPARATOR = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")


def _line_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        content = raw.rstrip("\r\n")
        end = offset + len(content)
        rows.append({"text": content, "start": offset, "end": end})
        offset += len(raw)
    return rows


def _is_table_line(value: str) -> bool:
    stripped = value.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _markdown_cells_with_spans(line_text: str, absolute_start: int) -> list[dict[str, Any]]:
    """Return trimmed Markdown cells with exact absolute source spans."""
    left = len(line_text) - len(line_text.lstrip())
    content = line_text.strip()
    base = absolute_start + left
    separators = [match.start() for match in re.finditer(r"(?<!\\)\|", content)]
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for position in separators:
        if position == 0 and cursor == 0:
            cursor = 1
            continue
        ranges.append((cursor, position))
        cursor = position + 1
    if cursor < len(content):
        ranges.append((cursor, len(content)))

    cells = []
    for cell_start, cell_end in ranges:
        while cell_start < cell_end and content[cell_start].isspace():
            cell_start += 1
        while cell_end > cell_start and content[cell_end - 1].isspace():
            cell_end -= 1
        cells.append({
            "text": content[cell_start:cell_end],
            "start": base + cell_start,
            "end": base + cell_end,
        })
    return cells


def _clean_table_cell(value: str) -> str:
    """Make table-cell text compact for retrieval without changing source text."""
    value = value.replace(r"\|", "|")
    value = re.sub(r"_{2,}", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _table_row_embedding_text(
    headers: list[str], cells: list[dict[str, Any]], section_title: str | None
) -> str:
    """Render a row as explicit header-to-value pairs for retrieval/model input."""
    lines = [f"Section: {section_title}"] if section_title else []
    for index, cell in enumerate(cells):
        label = headers[index].strip() if index < len(headers) else ""
        if not label:
            label = f"Column {index + 1}"
        value = _clean_table_cell(str(cell["text"])) or "[blank]"
        lines.append(f"{label}: {value}")
    return "\n".join(lines)


def _table_group_embedding_text(
    headers: list[str], rows: list[dict[str, Any]], section_title: str | None
) -> str:
    return "\n\n".join(
        _table_row_embedding_text(headers, row["cells"], section_title)
        for row in rows
    )


def _key_value_group_embedding_text(
    rows: list[dict[str, Any]], section_title: str | None
) -> str:
    """Render two-column field/value rows without inventing table headers."""
    paragraphs = []
    for row in rows:
        field = _clean_table_cell(str(row["cells"][0]["text"])).removesuffix(":").strip()
        value = _clean_table_cell(str(row["cells"][1]["text"]))
        lines = [f"Section: {section_title}"] if section_title else []
        lines.extend((f"Field: {field}", f"Value: {value}"))
        paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def _table_context_cell_records(
    headers: list[str], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Record the exact source span behind every rendered column/value pair."""
    records: list[dict[str, Any]] = []
    for row in rows:
        for column_index, cell in enumerate(row["cells"], start=1):
            label = (
                headers[column_index - 1].strip()
                if column_index <= len(headers) else ""
            ) or f"Column {column_index}"
            records.append({
                "row_index": int(row["row_index"]),
                "column_index": column_index,
                "column_header": label,
                "source_text": str(cell["text"]),
                "start_char_on_page": int(cell["start"]),
                "end_char_on_page": int(cell["end"]),
            })
    return records


def _is_heading_line(value: str) -> bool:
    stripped = value.strip()
    if not stripped or "|" in stripped:
        return False
    if _HEADING_MARKDOWN.match(stripped):
        return True
    letters = [char for char in stripped if char.isalpha()]
    return bool(
        len(stripped) <= 110
        and 2 <= len(letters)
        and stripped == stripped.upper()
        and len(stripped.split()) <= 16
    )


def _heading_title(text: str) -> str | None:
    candidates = []
    for line in text.splitlines():
        value = re.sub(r"^\s{0,3}#{1,6}\s*", "", line).strip()
        value = re.sub(r"^\d+(?:\.\d+)*\.?\s*$", "", value).strip()
        if value and any(char.isalpha() for char in value):
            candidates.append(value)
    return candidates[-1] if candidates else None


def _parse_blocks(page_text: str) -> list[dict[str, Any]]:
    """Identify headings, prose blocks and contiguous Markdown tables."""
    lines = _line_rows(page_text)
    raw_blocks: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        value = lines[index]["text"]
        if not value.strip():
            index += 1
            continue

        start_index = index
        if _is_table_line(value):
            kind = "table"
            index += 1
            while index < len(lines) and _is_table_line(lines[index]["text"]):
                index += 1
        elif _is_heading_line(value):
            kind = "heading"
            index += 1
            while index < len(lines) and _is_heading_line(lines[index]["text"]):
                index += 1
        else:
            kind = "text"
            index += 1
            while (
                index < len(lines)
                and lines[index]["text"].strip()
                and not _is_table_line(lines[index]["text"])
                and not _is_heading_line(lines[index]["text"])
            ):
                index += 1

        first = lines[start_index]
        last = lines[index - 1]
        start, end = first["start"], last["end"]
        while start < end and page_text[start].isspace():
            start += 1
        while end > start and page_text[end - 1].isspace():
            end -= 1
        if start == end:
            continue
        raw_blocks.append({
            "kind": kind,
            "start": start,
            "end": end,
            "text": page_text[start:end],
        })

    blocks: list[dict[str, Any]] = []
    pending_heading: dict[str, Any] | None = None
    current_section: str | None = None
    for block in raw_blocks:
        if block["kind"] == "heading":
            if pending_heading is None:
                pending_heading = dict(block)
            else:
                pending_heading["end"] = block["end"]
                pending_heading["text"] = page_text[pending_heading["start"]:block["end"]]
            title = _heading_title(block["text"])
            if title:
                current_section = title
            continue

        if pending_heading is not None:
            if block["kind"] == "text":
                blocks.append({
                    **block,
                    "start": pending_heading["start"],
                    "text": page_text[pending_heading["start"]:block["end"]],
                    "section_title": current_section,
                })
            else:
                block = {**block, "section_title": current_section}
                blocks.append(block)
            pending_heading = None
            continue

        block["section_title"] = current_section
        blocks.append(block)

    if pending_heading is not None:
        title = _heading_title(pending_heading["text"]) or current_section
        blocks.append({**pending_heading, "section_title": title})
    return blocks


def _collapse_with_map(text: str) -> tuple[str, list[int], list[int]]:
    output: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if output and output[-1] == " ":
                ends[-1] = index + 1
            elif output:
                output.append(" ")
                starts.append(index)
                ends.append(index + 1)
        else:
            output.append(char)
            starts.append(index)
            ends.append(index + 1)
    while output and output[0] == " ":
        output.pop(0)
        starts.pop(0)
        ends.pop(0)
    while output and output[-1] == " ":
        output.pop()
        starts.pop()
        ends.pop()
    return "".join(output), starts, ends


def _find_span(source: str, part: str, cursor: int = 0) -> tuple[int, int] | None:
    normalized, starts, ends = _collapse_with_map(source)
    normalized_part, _, _ = _collapse_with_map(part)
    if not normalized_part:
        return None
    normalized_cursor = 0
    while normalized_cursor < len(starts) and starts[normalized_cursor] < cursor:
        normalized_cursor += 1
    found = normalized.find(normalized_part, normalized_cursor)
    if found < 0:
        return None
    last = found + len(normalized_part) - 1
    return starts[found], ends[last]


def _segment(
    page_text: str,
    start: int,
    end: int,
    count_tokens: Callable[[Any, str], int],
    tokenizer: Any,
    *,
    structure_type: str,
    section_title: str | None,
    embedding_text: str | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    source_text = page_text[start:end]
    if not source_text.strip():
        raise ValueError("A structure-aware chunk cannot contain blank source text.")
    retrieval_text = embedding_text or source_text
    return {
        "start": start,
        "end": end,
        "text": source_text,
        "token_count_exact": count_tokens(tokenizer, source_text),
        "structure_type": structure_type,
        "section_title": section_title,
        "embedding_text": retrieval_text,
        "embedding_token_count_exact": count_tokens(tokenizer, retrieval_text),
        **metadata,
    }


def _split_table_block(
    page_text: str,
    block: dict[str, Any],
    tokenizer: Any,
    target_tokens: int,
    count_tokens: Callable[[Any, str], int],
    split_text_to_target: Callable[[str, Any, int], list[str]],
) -> list[dict[str, Any]]:
    """Keep table rows intact and make column/value relationships explicit."""
    start, end = int(block["start"]), int(block["end"])
    table_text = page_text[start:end]
    section_title = block.get("section_title")
    table_lines = [row for row in _line_rows(table_text) if row["text"].strip()]
    if not table_lines:
        return []

    separator_index = (
        1 if len(table_lines) > 1 and _TABLE_SEPARATOR.match(table_lines[1]["text"]) else None
    )
    header_index = 0
    data_start_index = separator_index + 1 if separator_index is not None else 1
    header_line = table_lines[header_index]

    # Two-column legal field/value tables have no header row. Their first row
    # (often an agreement reference) is data and must not be discarded.
    candidate_lines = [
        line for index, line in enumerate(table_lines) if index != separator_index
    ]
    candidate_cells = [
        _markdown_cells_with_spans(line["text"], start + line["start"])
        for line in candidate_lines
    ]
    is_key_value_table = (
        len(candidate_cells) >= 2
        and all(
            len(cells) == 2
            and str(cells[0]["text"]).strip().endswith(":")
            for cells in candidate_cells
        )
    )

    if is_key_value_table:
        headers = ["Field", "Value"]
        data_lines = candidate_lines
        header_start = start + header_line["start"]
        header_end_index = separator_index if separator_index is not None else header_index
        header_end = start + table_lines[header_end_index]["end"]
    else:
        headers = [cell["text"] for cell in _markdown_cells_with_spans(
            header_line["text"], start + header_line["start"]
        )]
        header_end_index = separator_index if separator_index is not None else header_index
        header_start = start + header_line["start"]
        header_end = start + table_lines[header_end_index]["end"]
        data_lines = table_lines[data_start_index:]
    header_source = page_text[header_start:header_end]

    rows: list[dict[str, Any]] = []
    for row_index, line in enumerate(data_lines, start=1):
        row_start = start + line["start"]
        cells = _markdown_cells_with_spans(line["text"], row_start)
        rows.append({
            "start": line["start"],
            "end": line["end"],
            "absolute_start": row_start,
            "absolute_end": start + line["end"],
            "cells": cells,
            "row_index": row_index,
        })

    if not rows:
        # Preserve header-only tables as source-faithful evidence.
        context = "\n".join(
            [f"Section: {section_title}"] if section_title else []
        ) + ("\n" if section_title else "") + "Table columns: " + "; ".join(headers)
        return [_segment(
            page_text, start, end, count_tokens, tokenizer,
            structure_type="table", section_title=section_title,
            embedding_text=context,
            table_header_text=header_source,
            table_header_start_char_on_page=header_start,
            table_header_end_char_on_page=header_end,
            table_context_format="column_labelled_cells_v2",
            table_context_kind="header_only",
            table_context_cells=[],
            table_continuation=False,
            table_row_group_index=1,
            chunk_warnings=["header_only_table"],
        )]

    output: list[dict[str, Any]] = []
    current_rows: list[dict[str, Any]] = []
    first_group = True

    def emit_group(group_rows: list[dict[str, Any]], include_source_header: bool) -> None:
        first_row, last_row = group_rows[0], group_rows[-1]
        source_start = start if include_source_header else int(first_row["absolute_start"])
        source_end = int(last_row["absolute_end"])
        embedding_text = (
            _key_value_group_embedding_text(group_rows, section_title)
            if is_key_value_table
            else _table_group_embedding_text(headers, group_rows, section_title)
        )
        if count_tokens(tokenizer, embedding_text) > target_tokens:
            raise ValueError("A column-labelled table row group exceeds the configured embedding token limit.")
        output.append(_segment(
            page_text, source_start, source_end, count_tokens, tokenizer,
            structure_type="table", section_title=section_title,
            embedding_text=embedding_text,
            table_header_text=header_source,
            table_header_start_char_on_page=header_start,
            table_header_end_char_on_page=header_end,
            table_context_format="column_labelled_cells_v2",
            table_context_kind="key_value_rows" if is_key_value_table else "rows",
            table_context_cells=_table_context_cell_records(headers, group_rows),
            table_continuation=not include_source_header,
            table_row_group_index=len(output) + 1,
            chunk_warnings=[],
        ))

    def emit_oversized_row_as_cells(row: dict[str, Any]) -> None:
        """Split only between cells; if needed, split within one cell under its label."""
        nonlocal first_group
        for cell_index, cell in enumerate(row["cells"]):
            label = headers[cell_index].strip() if cell_index < len(headers) else ""
            if not label:
                label = f"Column {cell_index + 1}"
            raw_cell = str(cell["text"])
            cleaned_cell = _clean_table_cell(raw_cell) or "[blank]"
            if is_key_value_table and cell_index == 0:
                cleaned_cell = cleaned_cell.removesuffix(":").strip()
            section_prefix = f"Section: {section_title}\n" if section_title else ""
            cell_prefix = f"{section_prefix}{label}: "
            full_context = cell_prefix + cleaned_cell
            base_metadata = {
                "table_header_text": header_source,
                "table_header_start_char_on_page": header_start,
                "table_header_end_char_on_page": header_end,
                "table_continuation": True,
                "table_row_group_index": len(output) + 1,
                "table_row_split_part": cell_index + 1,
                "chunk_warnings": ["table_row_preserved_by_cell_level_chunking"],
            }
            if count_tokens(tokenizer, full_context) <= target_tokens:
                output.append(_segment(
                    page_text, int(cell["start"]), int(cell["end"]), count_tokens, tokenizer,
                    structure_type="table", section_title=section_title,
                    embedding_text=full_context,
                    table_column_name=label,
                    table_column_index=cell_index + 1,
                    table_context_format="column_labelled_cells_v2",
                    table_context_kind="key_value_cells" if is_key_value_table else "cells",
                    table_context_cells=[{
                        "row_index": int(row["row_index"]),
                        "column_index": cell_index + 1,
                        "column_header": label,
                        "source_text": raw_cell,
                        "start_char_on_page": int(cell["start"]),
                        "end_char_on_page": int(cell["end"]),
                    }],
                    **base_metadata,
                ))
                continue

            prefix_tokens = count_tokens(tokenizer, cell_prefix)
            cell_budget = target_tokens - prefix_tokens - 2
            if cell_budget < 8:
                raise ValueError(
                    f"Table column label {label!r} leaves no safe token budget for its cell value."
                )
            parts = split_text_to_target(raw_cell, tokenizer, cell_budget)
            cursor = 0
            for part_index, part in enumerate(parts, start=1):
                span = _find_span(raw_cell, part, cursor)
                if span is None:
                    raise ValueError("Could not map a split table cell back to its source offsets.")
                cursor = span[1]
                absolute_start = int(cell["start"]) + span[0]
                absolute_end = int(cell["start"]) + span[1]
                part_value = _clean_table_cell(part) or "[blank]"
                if is_key_value_table and cell_index == 0:
                    part_value = part_value.removesuffix(":").strip()
                part_context = cell_prefix + part_value
                if count_tokens(tokenizer, part_context) > target_tokens:
                    raise ValueError("A labelled table-cell continuation exceeds the embedding token limit.")
                output.append(_segment(
                    page_text, absolute_start, absolute_end, count_tokens, tokenizer,
                    structure_type="table", section_title=section_title,
                    embedding_text=part_context,
                    table_column_name=label,
                    table_column_index=cell_index + 1,
                    table_header_text=header_source,
                    table_header_start_char_on_page=header_start,
                    table_header_end_char_on_page=header_end,
                    table_context_format="column_labelled_cells_v2",
                    table_context_kind="key_value_cells" if is_key_value_table else "cells",
                    table_context_cells=[{
                        "row_index": int(row["row_index"]),
                        "column_index": cell_index + 1,
                        "column_header": label,
                        "source_text": part,
                        "start_char_on_page": absolute_start,
                        "end_char_on_page": absolute_end,
                    }],
                    table_continuation=True,
                    table_row_group_index=len(output) + 1,
                    table_row_split_part=part_index,
                    chunk_warnings=["oversized_table_cell_split"],
                ))
        first_group = False

    for row in rows:
        candidate_rows = current_rows + [row]
        candidate_context = _table_group_embedding_text(headers, candidate_rows, section_title)
        if count_tokens(tokenizer, candidate_context) <= target_tokens:
            current_rows = candidate_rows
            continue

        if current_rows:
            emit_group(current_rows, first_group)
            first_group = False
            current_rows = []

        single_context = _table_group_embedding_text(headers, [row], section_title)
        if count_tokens(tokenizer, single_context) <= target_tokens:
            current_rows = [row]
            continue

        emit_oversized_row_as_cells(row)

    if current_rows:
        emit_group(current_rows, first_group)

    return output


def split_legal_page(
    page_text: str,
    tokenizer: Any,
    target_tokens: int,
    count_tokens: Callable[[Any, str], int],
    split_text_to_target: Callable[[str, Any, int], list[str]],
) -> list[dict[str, Any]]:
    """Create exact-offset chunks from full page text using legal structure.

    Table rows are atomic when possible and their embedding context contains
    explicit column-label/value pairs. Oversized tables split at row boundaries;
    an oversized row is split only between cells. ``text`` and source offsets
    remain exact slices of the normalized source page.
    """
    if target_tokens < 16:
        raise ValueError("target_tokens must be at least 16.")
    blocks = _parse_blocks(page_text)
    output: list[dict[str, Any]] = []
    pending_start: int | None = None
    pending_end: int | None = None
    pending_section: str | None = None

    def flush_text() -> None:
        nonlocal pending_start, pending_end, pending_section
        if pending_start is not None and pending_end is not None:
            output.append(_segment(
                page_text, pending_start, pending_end, count_tokens, tokenizer,
                structure_type="text", section_title=pending_section,
                chunk_warnings=[],
            ))
        pending_start = pending_end = None
        pending_section = None

    for block in blocks:
        if block["kind"] == "table":
            flush_text()
            output.extend(_split_table_block(
                page_text, block, tokenizer, target_tokens, count_tokens, split_text_to_target
            ))
            continue

        block_start, block_end = int(block["start"]), int(block["end"])
        block_text = page_text[block_start:block_end]
        parts = split_text_to_target(block_text, tokenizer, target_tokens)
        if not parts:
            continue
        section_title = block.get("section_title")
        cursor = 0
        part_spans: list[tuple[int, int, str]] = []
        for part in parts:
            span = _find_span(block_text, part, cursor)
            if span is None:
                raise ValueError("Could not map a legal text chunk back to its source-page offsets.")
            cursor = span[1]
            part_spans.append((block_start + span[0], block_start + span[1], part))

        for part_start, part_end, _part_text in part_spans:
            if count_tokens(tokenizer, page_text[part_start:part_end]) > target_tokens:
                raise ValueError("Legal text splitter produced a chunk above the token target.")
            if pending_start is None:
                pending_start, pending_end, pending_section = part_start, part_end, section_title
                continue
            if pending_section != section_title:
                flush_text()
                pending_start, pending_end, pending_section = part_start, part_end, section_title
                continue
            candidate = page_text[pending_start:part_end]
            if count_tokens(tokenizer, candidate) <= target_tokens:
                pending_end = part_end
            else:
                flush_text()
                pending_start, pending_end, pending_section = part_start, part_end, section_title

    flush_text()
    output.sort(key=lambda row: (int(row["start"]), int(row["end"])))

    # Every returned chunk must map to one exact, non-overlapping source span.
    previous_end = -1
    for row in output:
        if row["start"] < previous_end:
            raise ValueError("Legal chunk output contains overlapping source spans.")
        if page_text[row["start"]:row["end"]] != row["text"]:
            raise ValueError("Legal chunk text does not match its source-page offsets.")
        previous_end = row["end"]
    return output
