"""Markup the theme styles.

In the option lists that sphinx-argparse generates, the choices and the default of an
option become labelled rows below its description. A very long word in inline code is
marked, so that it may wrap on a narrow screen.
"""

import re

from docutils import nodes

_CHOICES = "Possible choices: "
_DEFAULT = "Default: "
# A list item on a 320 px wide screen holds 33 characters of inline code.
_LONG_WORD = 30
_HEADINGS = {
    "Positional Arguments": "Positional arguments",
    "Named Arguments": "Named arguments",
}


def _row(kind, label, values):
    shown = nodes.inline(classes=["bn-opt-values"])
    for index, value in enumerate(values):
        if index:
            shown.append(nodes.Text(" "))
        shown.append(nodes.literal("", value))

    row = nodes.paragraph(classes=["bn-opt-meta", f"bn-opt-{kind}"])
    row.append(nodes.inline("", label, classes=["bn-opt-label"]))
    row.append(nodes.Text(" "))
    row.append(shown)
    return row


def _unquoted(text):
    quote = text[:1]
    quoted = len(text) > 2 and quote in ("'", '"') and text.endswith(quote)

    if quoted and quote not in text[1:-1]:
        return text[1:-1]

    return None


def _default_values(text):
    """The values of a default that is shown as a Python string or list of strings."""
    value = _unquoted(text)

    if value is not None:
        return [value]

    if text.startswith("[") and text.endswith("]"):
        values = [_unquoted(item) for item in text[1:-1].split(", ")]

        if all(item is not None for item in values):
            return values

    return [text]


def _is_long(word):
    # An option name would wrap after its dashes.
    return len(word) >= _LONG_WORD and not word.startswith("-")


def _mark_long_words(literal):
    if len(literal.children) != 1 or not isinstance(literal[0], nodes.Text):
        return

    parts = re.split(r"(\s+)", literal.astext())

    if not any(_is_long(part) for part in parts):
        return

    literal.clear()

    for part in parts:
        if _is_long(part):
            literal.append(nodes.inline("", part, classes=["bn-wrap"]))
        elif part:
            literal.append(nodes.Text(part))


def _mark(app, doctree):
    for title in doctree.findall(nodes.title):
        heading = _HEADINGS.get(title.astext())
        if heading:
            title.clear()
            title.append(nodes.Text(heading))

    for description in doctree.findall(nodes.description):
        if not isinstance(description.parent, nodes.option_list_item):
            continue

        choices = default = None

        for paragraph in list(description.children):
            if not isinstance(paragraph, nodes.paragraph):
                continue

            text = paragraph.astext()

            if len(paragraph.children) == 1 and text.startswith(_CHOICES):
                choices = _row("choices", "Choices", text[len(_CHOICES) :].split(", "))
            elif (
                len(paragraph.children) == 2
                and paragraph[0].astext() == _DEFAULT
                and isinstance(paragraph[1], nodes.literal)
            ):
                values = _default_values(paragraph[1].astext())
                default = _row("default", "Default", values)
            else:
                continue

            description.remove(paragraph)

        description.extend(row for row in (choices, default) if row is not None)

    for literal in list(doctree.findall(nodes.literal)):
        _mark_long_words(literal)


def setup(app):
    # Before the collectors, so the table of contents gets the changed headings.
    app.connect("doctree-read", _mark, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
