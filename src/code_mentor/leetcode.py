"""LeetCode topic selection and statement extraction for the global site."""

from __future__ import annotations

import random
import re
from html.parser import HTMLParser

from .rules import MAX_PROBLEM_LENGTH


_TOPICS = {
    "binary-search": ("поиск", "бинарный поиск", "двоичный поиск"),
    "hash-table": ("хеш таблиц", "хэш таблиц", "словар", "множеств", "dict", "set"),
    "stack": ("стек", "скобк"),
    "string": ("строк", "строч", "str"),
    "array": ("массив", "спис", "индекс", "list", "index"),
    "sorting": ("сортиров", "sort"),
    "recursion": ("рекурс",),
    "math": ("математ", "арифмет", "arithmetic"),
    "simulation": (
        "цикл", "границ", "услов", "синтаксис", "range", "loop", "for", "while",
        "condition", "python basics", "syntax", "off by one", "boundary", "bounds",
    ),
    "two-pointers": ("два указателя",),
    "dynamic-programming": ("динамическ",),
    "queue": ("очеред",),
    "tree": ("дерев",),
    "graph": ("граф",),
    "matrix": ("матриц",),
}


def search_filter(concept: str) -> dict:
    topic = re.sub(r"[\W_]+", " ", concept.casefold()).strip()
    if not topic:
        raise ValueError("Для подбора задачи LeetCode нужна тема.")
    for tag, aliases in _TOPICS.items():
        for alias in (tag.replace("-", " "), *aliases):
            suffix = r"s?\b" if alias.isascii() else ""
            if re.search(rf"\b{alias}{suffix}", topic):
                return {"tags": [tag]}
    if re.fullmatch(r"[a-z0-9 ]{2,60}", topic):
        return {"searchKeywords": topic}
    raise ValueError("Не удалось подобрать тег LeetCode. Уточни тему, например «списки» или «стек».")


def candidates(data: dict, filters: dict, limit: int) -> list[str]:
    result = data.get("problems")
    if not isinstance(result, dict) or not isinstance(result.get("questions"), list):
        raise ValueError("MCP LeetCode: некорректный ответ поиска.")
    slugs = []
    for item in result["questions"][:limit]:
        if not isinstance(item, dict) or item.get("isPaidOnly") or item.get("paidOnly"):
            continue
        if str(item.get("difficulty", "")).upper() != filters["difficulty"]:
            continue
        tags = item.get("topicTags")
        if not isinstance(tags, list) or not all(tag in tags for tag in filters.get("tags", [])):
            continue
        if filters.get("searchKeywords", "") not in str(item.get("title", "")).casefold():
            continue
        slug = item.get("titleSlug")
        if isinstance(slug, str) and re.fullmatch(r"[a-z0-9-]+", slug) and slug not in slugs:
            slugs.append(slug)
    random.shuffle(slugs)
    return slugs


class _StatementParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "li", "pre", "div", "tr"}:
            self.parts.append("\n")
        elif tag in {"sup", "sub"}:
            self.parts.append("^(" if tag == "sup" else "_(")
        elif tag == "img":
            self.parts.append(dict(attrs).get("alt") or "")

    def handle_endtag(self, tag):
        if tag in {"p", "li", "pre", "div", "tr"}:
            self.parts.append("\n")
        elif tag in {"sup", "sub"}:
            self.parts.append(")")

    def handle_data(self, data):
        self.parts.append(data)


def statement_text(content: str) -> str:
    parser = _StatementParser()
    parser.feed(content)
    parser.close()
    text = "".join(parser.parts).replace("\xa0", " ").strip()
    return re.sub(r"\n(?:[ \t]*\n)+", "\n\n", text) if len(text) <= MAX_PROBLEM_LENGTH else ""


def statement(data: dict, slug: str) -> str:
    problem = data.get("problem")
    if not isinstance(problem, dict) or problem.get("isPaidOnly") or problem.get("paidOnly"):
        return ""
    if problem.get("titleSlug") != slug:
        return ""
    content = problem.get("content")
    if not isinstance(content, str) or not content.strip():
        return ""
    text = statement_text(content)
    if not text:
        return ""
    title = problem.get("title") or slug
    text = f"{title}\n\n{text}"
    return text if len(text) <= MAX_PROBLEM_LENGTH else ""
