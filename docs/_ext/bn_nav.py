"""Navigation context for the BirdNET theme.

The root document's toctree entries become the header's sections; the sidebar shows
the tree of the section the current page belongs to.
"""


def _parents(env):
    parents = {}
    for parent, children in env.toctree_includes.items():
        for child in children:
            parents.setdefault(child, parent)
    return parents


def _section_of(docname, parents, root):
    path = [docname]
    while path[-1] in parents and parents[path[-1]] != root:
        if parents[path[-1]] in path:
            return None, []
        path.append(parents[path[-1]])
    if parents.get(path[-1]) != root:
        return None, []
    return path[-1], path


def _title(env, docname):
    title = env.titles.get(docname)
    return title.astext() if title is not None else docname


def _tree(app, pagename, docname, path):
    env = app.env
    items = []
    for child in env.toctree_includes.get(docname, []):
        on_path = child in path
        items.append(
            {
                "title": _title(env, child),
                "link": app.builder.get_relative_uri(pagename, child),
                "current": on_path,
                "active": child == pagename,
                "children": _tree(app, pagename, child, path) if on_path else [],
            }
        )
    return items


def _context(app, pagename, templatename, context, doctree):
    env = app.env
    root = app.config.root_doc
    parents = _parents(env)
    section, path = _section_of(pagename, parents, root)

    context["bn_sections"] = [
        {
            "title": env.metadata[docname].get("bn-nav-title") or _title(env, docname),
            "badge": env.metadata[docname].get("bn-nav-badge"),
            "link": app.builder.get_relative_uri(pagename, docname),
            "active": docname == section,
        }
        for docname in env.toctree_includes.get(root, [])
    ]
    context["bn_section"] = None
    context["bn_sidebar"] = []
    if section is not None:
        context["bn_section"] = {
            "title": _title(env, section),
            "link": app.builder.get_relative_uri(pagename, section),
            "active": section == pagename,
        }
        context["bn_sidebar"] = _tree(app, pagename, section, path)


def setup(app):
    app.connect("html-page-context", _context)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
