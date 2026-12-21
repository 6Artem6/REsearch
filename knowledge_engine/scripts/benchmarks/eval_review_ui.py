"""Минимальный локальный веб-интерфейс ручной разметки (stdlib, только 127.0.0.1).

Показывает пункты из готовых ``*.md`` выборок ``eval_review`` и пишет поле
``human`` (и комментарий) в соответствующий ``*_labels.jsonl`` атомарно.
Файлы-ключи с вердиктами судьи не читает — разметка остаётся слепой. Исключение —
разбор расхождений судей: когда размечены все пункты, ключ раскрывается и итог
(кто прав чаще) считается и показывается автоматически.

  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_review \
      serve --eval-dir knowledge_engine/.runs/eval   # → http://127.0.0.1:8777
"""

from __future__ import annotations

import html
import json
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

RETRIEVAL_OPTIONS = ("relevant", "partial", "irrelevant")
EVALUATOR_OPTIONS = ("judge", "evaluator", "both", "neither")
AUDIT_OPTIONS = ("absent", "missed")
ADJUDICATION_OPTIONS = ("A", "B", "neither", "ambiguous")


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    md: str
    labels: str
    options: tuple[str, ...] = ()  # пусто — поля и варианты берутся из строки (диалоги)
    option_labels: tuple[tuple[str, str], ...] = ()  # подписи вариантов для человека


DATASETS = (
    Dataset(
        "retrieval",
        "Релевантность чанков (§2)",
        "review_retrieval/review_retrieval.md",
        "review_retrieval/review_retrieval_labels.jsonl",
        RETRIEVAL_OPTIONS,
    ),
    Dataset(
        "dialog",
        "Диалоги (§3)",
        "review_dialog/review.md",
        "review_dialog/review_labels.jsonl",
    ),
    Dataset(
        "evaluator",
        "Судья против оценщика, E5 (§3)",
        "review_dialog/evaluator_disagreements.md",
        "review_dialog/evaluator_disagreements_labels.jsonl",
        EVALUATOR_OPTIONS,
    ),
    Dataset(
        "audit",
        "Пустой пул (§4)",
        "audit_empty_pool/audit_empty_pool.md",
        "audit_empty_pool/audit_empty_pool_labels.jsonl",
        AUDIT_OPTIONS,
    ),
    Dataset(
        "adjudication",
        "Claude против Gemini: разбор расхождений",
        "crosscheck/adjudication.md",
        "crosscheck/adjudication_labels.jsonl",
        ADJUDICATION_OPTIONS,
        (
            ("A", "Прав A"),
            ("B", "Прав B"),
            ("neither", "Оба неправы (верный вердикт — в комментарии)"),
            ("ambiguous", "Не могу решить однозначно"),
        ),
    ),
)
_LOCK = threading.Lock()
_ITEM_RE = re.compile(r"^## (\d+)\. ", re.M)


# --------------------------------------------------------------------------- data


def split_sections(md: str) -> tuple[str, dict[int, str]]:
    """Вступление + разделы пунктов. Номера должны идти подряд: «## N.» внутри текста чанка не считается."""
    sections: dict[int, str] = {}
    starts: list[tuple[int, int]] = []
    expected = 1
    for m in _ITEM_RE.finditer(md):
        if int(m.group(1)) == expected:
            starts.append((expected, m.start()))
            expected += 1
    intro = md[: starts[0][1]] if starts else md
    for i, (n, pos) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(md)
        sections[n] = md[pos:end]
    return intro, sections


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def save_row(path: Path, row: dict[str, Any]) -> None:
    """Заменить строку с тем же n; остальные строки перечитываются с диска и не трогаются."""
    with _LOCK:
        rows = read_rows(path)
        rows = [row if r["n"] == row["n"] else r for r in rows]
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        tmp.replace(path)


def is_done(row: dict[str, Any]) -> bool:
    human = row.get("human")
    values = human.values() if isinstance(human, dict) else [human]
    return all(str(v or "").strip() for v in values)


def dialog_fields(kind: str) -> dict[str, tuple[str, ...]]:
    from knowledge_engine.scripts.benchmarks.eval_review import _field_options

    return {name: opts for name, (opts, _) in _field_options(kind).items()}


def apply_form(
    ds: Dataset, row: dict[str, Any], form: dict[str, list[str]]
) -> dict[str, Any]:
    """Значения формы → строка меток; недопустимые значения отбрасываются."""
    first = {k: (v[0] if v else "") for k, v in form.items()}
    new = dict(row)
    new["comment"] = first.get("comment", "").strip()
    if ds.options:
        value = first.get("human", "")
        new["human"] = value if value in ds.options else ""
    else:
        allowed = dialog_fields(row["kind"])
        new["human"] = {
            f: (first.get(f, "") if first.get(f, "") in opts else "")
            for f, opts in allowed.items()
        }
    if ds.name == "audit":
        new["missed_keys"] = [
            k.strip()
            for k in re.split(r"[,\s]+", first.get("missed_keys", ""))
            if k.strip()
        ]
    return new


def adjudication_result(
    eval_dir: Path, labels: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Итог разбора — только когда размечены все пункты; пишет adjudication_result.json."""
    if not labels or not all(map(is_done, labels)):
        return None
    from knowledge_engine.scripts.benchmarks.eval_crosscheck import score_adjudication

    key = read_rows(eval_dir / "crosscheck" / "adjudication_key.jsonl")
    res = score_adjudication(labels, key)
    (eval_dir / "crosscheck" / "adjudication_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res


_RESULT_NAMES = {
    "claude_right": "прав Claude",
    "gemini_right": "прав Gemini",
    "disagreed_neither": "оба неправы",
    "disagreed_ambiguous": "неоднозначно",
    "agreed_both_right": "согласны и правы",
    "agreed_both_wrong": "согласны, но оба неправы",
    "agreed_ambiguous": "согласны, неоднозначно",
}


def _result_html(res: dict[str, Any]) -> str:
    items = "".join(
        f"<li>{_RESULT_NAMES.get(k, k)}: <b>{v}</b></li>" for k, v in res.items()
    )
    return (
        f"<section class=result><h2>Итог (ключ раскрыт)</h2><ul>{items}</ul></section>"
    )


# --------------------------------------------------------------------------- html

_CSS = """
body{font-family:system-ui,sans-serif;margin:0;display:flex;height:100vh}
main{flex:1;overflow:auto;padding:16px 24px}
aside{width:340px;border-left:1px solid #ddd;padding:16px;overflow:auto;background:#fafafa}
pre{white-space:pre-wrap;word-break:break-word;font-size:13px;line-height:1.45}
nav a{margin-right:6px;text-decoration:none}
.done{color:#2a7}.todo{color:#c33}
fieldset{border:1px solid #ddd;margin:0 0 10px;padding:6px 10px}
label{display:block;cursor:pointer;padding:2px 0}
textarea,input[type=text]{width:100%;box-sizing:border-box}
button{padding:8px 16px;margin-top:8px}
article pre,main details pre{background:#f6f6f6;padding:8px 10px;border-radius:4px}
article h2{margin-top:4px}article h3{margin:18px 0 6px;font-size:15px}
.task{background:#fff7e0;border:1px solid #e5c76b;padding:8px 16px;margin:10px 0}
.task h2{font-size:17px;margin:6px 0}.verdicts span{display:block;font-size:15px;padding:2px 0}
.result{background:#eef8f0;border:1px solid #9c9;padding:8px 16px;margin-bottom:12px}
.grid a{display:inline-block;width:28px;text-align:center;margin:2px;padding:2px;border:1px solid #ccc}
"""


def _page(title: str, body: str) -> bytes:
    return (
        f"<!doctype html><html lang=ru><meta charset=utf-8><title>{html.escape(title)}</title>"
        f"<style>{_CSS}</style>{body}</html>"
    ).encode()


def _radio_group(
    name: str,
    options: tuple[str, ...],
    current: str,
    labels: dict[str, str] | None = None,
    legend: str = "",
) -> str:
    labels = labels or {}
    items = "".join(
        f'<label><input type=radio name="{name}" value="{o}"{" checked" if o == current else ""}> '
        f"{html.escape(labels.get(o, o))}</label>"
        for o in options
    )
    return f"<fieldset><legend>{html.escape(legend or name)}</legend>{items}</fieldset>"


def md_to_html(text: str) -> str:
    """Markdown → HTML; сырой HTML из текста не исполняется, а экранируется."""
    try:
        import markdown
    except ImportError:
        return f"<pre>{html.escape(text)}</pre>"
    md = markdown.Markdown(extensions=["fenced_code", "tables"])
    md.preprocessors.deregister("html_block")
    md.inlinePatterns.deregister("html")
    return md.convert(text)


_VERDICT_RE = re.compile(r"\*\*A: (\w+)\*\*\s+·\s+\*\*B: (\w+)\*\*")
_VERDICT_RU = {
    "yes": "подходит — во фрагменте есть ответ",
    "partial": "частично — по теме, но сам не отвечает",
    "no": "не подходит",
}


def adjudication_task(section: str) -> str:
    """Блок задания: что сказали A и B и что отметить."""
    m = _VERDICT_RE.search(section)
    if not m:
        return ""
    a, b = m.groups()
    same = (
        "<p>Здесь судьи <b>согласны</b>. Если вердикт верный — отметьте «Оба правы»; если нет — «Оба неправы».</p>"
        if a == b
        else "<p>Судьи <b>разошлись</b>. Прочитайте запрос и фрагмент ниже и отметьте справа, чей вердикт верен.</p>"
    )
    return (
        "<section class=task><h2>Подходит ли этот фрагмент, чтобы тьютор ответил на запрос?</h2>"
        f"<p class=verdicts><span>Судья <b>A</b>: <code>{a}</code> — {_VERDICT_RU.get(a, a)}</span>"
        f"<span>Судья <b>B</b>: <code>{b}</code> — {_VERDICT_RU.get(b, b)}</span></p>{same}</section>"
    )


def index_page(eval_dir: Path) -> bytes:
    rows = []
    for ds in DATASETS:
        path = eval_dir / ds.labels
        if not path.exists():
            rows.append(f"<li>{ds.title}: нет файла <code>{ds.labels}</code></li>")
            continue
        labels = read_rows(path)
        done = sum(map(is_done, labels))
        rows.append(
            f'<li><a href="/d/{ds.name}">{ds.title}</a> — {done} / {len(labels)}</li>'
        )
        if ds.name == "adjudication" and (res := adjudication_result(eval_dir, labels)):
            rows.append(f"<li style=list-style:none>{_result_html(res)}</li>")
    return _page(
        "Разметка", f"<main><h1>Ручная разметка</h1><ul>{''.join(rows)}</ul></main>"
    )


def item_page(eval_dir: Path, ds: Dataset, n: int | None) -> bytes:
    labels = read_rows(eval_dir / ds.labels)
    intro, sections = split_sections((eval_dir / ds.md).read_text(encoding="utf-8"))
    by_n = {r["n"]: r for r in labels}
    if n is None:
        n = next((r["n"] for r in labels if not is_done(r)), labels[0]["n"])
    row = by_n[n]
    grid = "".join(
        f'<a class="{"done" if is_done(r) else "todo"}" href="/d/{ds.name}?n={r["n"]}"'
        f'{" style=font-weight:bold" if r["n"] == n else ""}>{r["n"]}</a>'
        for r in labels
    )
    section = sections.get(n, "(раздел не найден в .md)")
    if ds.options:
        options, option_labels = ds.options, dict(ds.option_labels)
        verdicts = _VERDICT_RE.search(section) if ds.name == "adjudication" else None
        if verdicts and verdicts.group(1) == verdicts.group(2):
            # Вердикты совпали: «Оба правы» сохраняется как A (так его и считает score_adjudication).
            options = ("A", "neither", "ambiguous")
            option_labels = {**option_labels, "A": "Оба правы"}
        controls = _radio_group(
            "human",
            options,
            str(row.get("human") or ""),
            option_labels,
            "Ваше решение" if ds.option_labels else "",
        )
    else:
        controls = "".join(
            _radio_group(f, opts, str(row["human"].get(f, "")))
            for f, opts in dialog_fields(row["kind"]).items()
        )
    if ds.name == "audit":
        controls += (
            "<fieldset><legend>missed_keys (через запятую)</legend>"
            f'<input type=text name=missed_keys value="{html.escape(", ".join(row.get("missed_keys") or []))}">'
            "</fieldset>"
        )
    done = sum(map(is_done, labels))
    res = adjudication_result(eval_dir, labels) if ds.name == "adjudication" else None
    body = (
        f"<main><nav><a href='/'>← все наборы</a> · {ds.title} · {done}/{len(labels)}</nav>"
        f"{_result_html(res) if res else ''}"
        f"{adjudication_task(section) if ds.name == 'adjudication' else ''}"
        f"<details><summary>Инструкция</summary>{md_to_html(intro)}</details>"
        f"<article>{md_to_html(section)}</article></main>"
        f"<aside><form method=post action='/d/{ds.name}?n={n}'>"
        f"<h3>Пункт {n}</h3>{controls}"
        f"<fieldset><legend>Комментарий</legend><textarea name=comment rows=3>"
        f"{html.escape(row.get('comment') or '')}</textarea></fieldset>"
        f"<button type=submit>Сохранить и дальше</button></form>"
        f"<p class=grid>{grid}</p></aside>"
    )
    return _page(f"{ds.title} · {n}", body)


# --------------------------------------------------------------------------- server


def make_handler(eval_dir: Path) -> type[BaseHTTPRequestHandler]:
    datasets = {ds.name: ds for ds in DATASETS}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> tuple[Dataset | None, int | None]:
            url = urlparse(self.path)
            parts = url.path.strip("/").split("/")
            if len(parts) != 2 or parts[0] != "d" or parts[1] not in datasets:
                return None, None
            q = parse_qs(url.query).get("n")
            return datasets[parts[1]], int(q[0]) if q else None

        def do_GET(self) -> None:  # noqa: N802
            if urlparse(self.path).path == "/":
                return self._send(index_page(eval_dir))
            ds, n = self._route()
            if ds is None or not (eval_dir / ds.labels).exists():
                return self._send(b"not found", 404)
            self._send(item_page(eval_dir, ds, n))

        def do_POST(self) -> None:  # noqa: N802
            ds, n = self._route()
            if ds is None or n is None:
                return self._send(b"not found", 404)
            length = int(self.headers.get("Content-Length") or 0)
            form = parse_qs(
                self.rfile.read(length).decode("utf-8"), keep_blank_values=True
            )
            path = eval_dir / ds.labels
            row = next(r for r in read_rows(path) if r["n"] == n)
            save_row(path, apply_form(ds, row, form))
            rows = read_rows(path)
            nxt = next((r["n"] for r in rows if r["n"] > n and not is_done(r)), None)
            nxt = nxt or next((r["n"] for r in rows if not is_done(r)), n)
            self.send_response(303)
            self.send_header("Location", f"/d/{ds.name}?n={nxt}")
            self.end_headers()

        def log_message(self, *_: Any) -> None:
            pass

    return Handler


def serve(eval_dir: Path, port: int) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(eval_dir))
    print(f"Разметка: http://127.0.0.1:{port}  (Ctrl+C — остановить)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
