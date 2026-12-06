"""Markdown-aware document loader and chunker for docs/."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_DOC_ID_RE = re.compile(r"\*\*Document ID:\*\*\s*([A-Za-z0-9\-_]+)")


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed text chunk with source attribution metadata."""

    chunk_id: str
    source: str
    title: str
    doc_id: str
    section: str
    category: str
    text: str


def _split_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # Prefer breaking at paragraph or sentence boundary
            boundary = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 3:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_markdown_file(
    file_path: Path,
    *,
    docs_root: Path,
    max_chars: int = 850,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Parse a markdown file into section-aware chunks with metadata."""
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    rel_path = file_path.relative_to(docs_root).as_posix()
    category = file_path.parent.name if file_path.parent != docs_root else "general"

    lines = raw.splitlines()
    title = file_path.stem.replace("_", " ").title()
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    doc_id_match = _DOC_ID_RE.search(raw)
    doc_id = doc_id_match.group(1) if doc_id_match else file_path.stem

    # Split into level-2 sections while preserving the heading
    sections: list[tuple[str, str]] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, body))
            current_section = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_section, tail))

    chunks: list[DocumentChunk] = []
    seq = 0
    for section_name, section_body in sections:
        pieces = _split_with_overlap(section_body, max_chars=max_chars, overlap=overlap)
        for piece in pieces:
            enriched_text = f"[{title} | {section_name}]\n{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rel_path}::{seq}",
                    source=rel_path,
                    title=title,
                    doc_id=doc_id,
                    section=section_name,
                    category=category,
                    text=enriched_text,
                )
            )
            seq += 1

    return chunks


def load_and_chunk_docs(
    docs_dir: Path,
    *,
    max_chars: int = 850,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Load and chunk all markdown documents inside `docs_dir`."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: '{docs_dir}'")

    all_chunks: list[DocumentChunk] = []
    for md_file in sorted(docs_dir.rglob("*.md")):
        all_chunks.extend(
            chunk_markdown_file(
                md_file,
                docs_root=docs_dir,
                max_chars=max_chars,
                overlap=overlap,
            )
        )
    return all_chunks
