"""Reversible formatting recovery for archived and live model responses."""

import re


BOLD = re.compile(r"(?<!\*)\*\*(?![\s*])([^*\n]+?)(?<!\s)\*\*(?!\*)")


def bold_text_with_offsets(text: str) -> tuple[str, list[int]]:
    """Remove paired bold markers and map each remaining character to the source."""
    offsets = []
    cursor = 0
    for match in BOLD.finditer(text):
        offsets.extend(range(cursor, match.start()))
        offsets.extend(range(match.start(1), match.end(1)))
        cursor = match.end()
    offsets.extend(range(cursor, len(text)))
    return "".join(text[offset] for offset in offsets), offsets


def deduplicate_roles(extraction: dict) -> list[int]:
    """Remove repeated identical roles from parsed output without changing role order."""
    nodes = extraction.get("nodes")
    if not isinstance(nodes, list):
        return []
    changed = []
    for index, node in enumerate(nodes):
        roles = node.get("roles") if isinstance(node, dict) else None
        if isinstance(roles, list) and all(isinstance(role, str) for role in roles):
            unique = list(dict.fromkeys(roles))
            if len(unique) != len(roles):
                node["roles"] = unique
                changed.append(index)
    return changed
