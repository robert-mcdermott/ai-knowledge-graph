"""What the library page needs to know about a collection: a small drawing, its themes, and a copy to take away."""
from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import zipfile
from datetime import datetime
from xml.sax.saxutils import quoteattr

import networkx as nx

from knowledge_graph.visualization import (
    TYPE_SHAPES,
    _detect_communities,
    community_color,
    display_name,
    entity_types,
)
from knowledge_graph.workspace import workspace_path

WIDTH, HEIGHT, MARGIN = 380, 170, 14
MAX_DRAWN = 60       # more marks than this are a blur at the size of a card
TRASH = ".trash"


def _themes(triples):
    """The graph and its themes, numbered as on the graph page (which adds nodes and edges in this order)."""
    graph = nx.Graph()
    graph.add_nodes_from(sorted({t["subject"] for t in triples} | {t["object"] for t in triples}))
    graph.add_edges_from(sorted((t["subject"], t["object"]) for t in triples))
    return graph, _detect_communities(graph, set(graph))[0]


def _layout(graph, partition, rounds=90):
    """Positions from a small force simulation, the same every time for the same graph."""
    rng, nodes = random.Random(7), list(graph)
    count = max(partition.values(), default=0) + 1
    at = {n: [math.cos(2 * math.pi * partition[n] / count) + rng.uniform(-.3, .3),
              math.sin(2 * math.pi * partition[n] / count) + rng.uniform(-.3, .3)] for n in nodes}
    ideal = 1.6 / math.sqrt(max(len(nodes), 1))
    for step in range(rounds):
        push = {n: [0.0, 0.0] for n in nodes}
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                dx, dy = at[a][0] - at[b][0], at[a][1] - at[b][1]
                force = ideal * ideal / (dx * dx + dy * dy + 1e-4)
                push[a][0] += dx * force
                push[a][1] += dy * force
                push[b][0] -= dx * force
                push[b][1] -= dy * force
        for a, b in graph.edges:
            dx, dy = at[a][0] - at[b][0], at[a][1] - at[b][1]
            force = math.hypot(dx, dy) / ideal
            push[a][0] -= dx * force
            push[a][1] -= dy * force
            push[b][0] += dx * force
            push[b][1] += dy * force
        limit = 0.12 * (1 - step / rounds) + 0.005
        for n in nodes:
            length = math.hypot(*push[n]) or 1.0
            at[n][0] += push[n][0] / length * min(length, limit)
            at[n][1] += push[n][1] / length * min(length, limit)
    return at


def _mark(shape, x, y, r):
    """One entity, in the shape the graph page uses for its type."""
    if shape == "square":
        return f'<rect x="{x - r * .85:.1f}" y="{y - r * .85:.1f}" width="{r * 1.7:.1f}" height="{r * 1.7:.1f}"'
    corners = {"diamond": (4, -90, 1.2), "triangle": (3, -90, 1.2), "triangleDown": (3, 90, 1.2), "hexagon": (6, 0, 1.05)}.get(shape)
    if shape == "star":
        points = [(x + r * (1.35 if i % 2 == 0 else .6) * math.cos(math.radians(-90 + 36 * i)),
                   y + r * (1.35 if i % 2 == 0 else .6) * math.sin(math.radians(-90 + 36 * i))) for i in range(10)]
    elif corners:
        n, turn, size = corners
        points = [(x + r * size * math.cos(math.radians(turn + 360 * i / n)), y + r * size * math.sin(math.radians(turn + 360 * i / n)))
                  for i in range(n)]
    else:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"'
    return '<polygon points="' + " ".join(f"{px:.1f},{py:.1f}" for px, py in points) + '"'


def thumbnail(triples):
    """An SVG drawing of the best connected part of a collection, for its card."""
    graph, partition = _themes(triples)
    top = sorted(graph, key=lambda n: (-graph.degree(n), n))[:MAX_DRAWN]
    part = graph.subgraph(max(nx.connected_components(graph.subgraph(top)), key=lambda c: (len(c), min(c)))) if top else graph
    drawn = nx.Graph()   # a subgraph keeps no fixed order, and the layout depends on it
    drawn.add_nodes_from(sorted(part))
    drawn.add_edges_from(sorted(tuple(sorted(e)) for e in part.edges if e[0] != e[1]))
    at, types = _layout(drawn, partition), entity_types(triples)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">']
    if at:
        xs, ys = [p[0] for p in at.values()], [p[1] for p in at.values()]
        wide, high = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
        place = {n: (MARGIN + (p[0] - min(xs)) / wide * (WIDTH - 2 * MARGIN), MARGIN + (p[1] - min(ys)) / high * (HEIGHT - 2 * MARGIN))
                 for n, p in at.items()} if len(at) > 1 else {n: (WIDTH / 2, HEIGHT / 2) for n in at}
        most = max(graph.degree(n) for n in at) or 1
        for a, b in drawn.edges:
            (x1, y1), (x2, y2) = place[a], place[b]
            out.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke={quoteattr(community_color(partition[a]))} stroke-opacity=".5"/>')
        for n in sorted(drawn, key=lambda n: graph.degree(n)):
            mark = _mark(TYPE_SHAPES.get(types.get(n), "dot"), *place[n], 3.4 + 5.5 * math.sqrt(graph.degree(n) / most))
            out.append(f"{mark} fill={quoteattr(community_color(partition[n]))}/>")
    return "".join(out) + "</svg>"


def main_themes(triples, names, count=3):
    """``[{name, color}]`` for the largest themes, with their stored names or their best connected entity."""
    graph, partition = _themes(triples)
    members = {}
    for node, theme in partition.items():
        members.setdefault(theme, []).append(node)
    return [{"name": names.get(theme) or "Around " + display_name(min(members[theme], key=lambda n: (-graph.degree(n), n))),
             "color": community_color(theme)} for theme in sorted(members)[:count]]


def collection_files(path):
    """The files that make up a collection, those of them that exist."""
    stem = os.path.splitext(path)[0]
    return [p for p in (path, workspace_path(path), stem + ".meta.json", stem + ".html") if os.path.lexists(p)]


def move_to_trash(path):
    """Move a collection's files to a dated folder inside ``.trash``, next to the collections. Nothing is erased."""
    root = os.path.join(os.path.dirname(path), TRASH)
    base = f"{os.path.splitext(os.path.basename(path))[0]} {datetime.now():%Y-%m-%d %H.%M.%S}"
    folder, n = os.path.join(root, base), 2
    while os.path.lexists(folder):
        folder, n = os.path.join(root, f"{base} ({n})"), n + 1
    os.makedirs(folder)
    files = collection_files(path)
    # The graph file goes last: until then the collection is still listed and the move can be repeated.
    for source in files[1:] + files[:1]:
        shutil.move(source, os.path.join(folder, os.path.basename(source)))
    return folder


def archive(name, path, html):
    """A zip with the offline page and the data files, which can be put into any collections folder."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr(f"{name}/{name}.html", html)
        for source in collection_files(path):
            if source.endswith(".json"):
                with open(source, encoding="utf-8") as f:
                    text = f.read()
                json.loads(text)   # never hand out a file that could not be read back
                out.writestr(f"{name}/{os.path.basename(source)}", text)
    return buffer.getvalue()
