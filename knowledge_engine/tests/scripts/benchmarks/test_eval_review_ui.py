"""Веб-интерфейс разметки: разбор .md, запись меток, слепота."""

import json

from knowledge_engine.scripts.benchmarks import eval_review_ui as ui

MD = "# Заголовок\n\nИнструкция\n\n## 1. `a`\n\nтекст\n## AST External\n## 5. не пункт\n\n## 2. `b`\n\nещё\n"


def test_split_sections_requires_consecutive_numbers():
    intro, sections = ui.split_sections(MD)
    assert intro.startswith("# Заголовок") and "## 1." not in intro
    assert set(sections) == {1, 2}
    assert "## AST External" in sections[1] and "## 5. не пункт" in sections[1]


def test_apply_form_retrieval_rejects_unknown_values():
    ds = ui.DATASETS[0]
    row = {"n": 1, "id": "x", "human": "", "comment": ""}
    assert (
        ui.apply_form(ds, row, {"human": ["relevant"], "comment": [" да "]})["human"]
        == "relevant"
    )
    bad = ui.apply_form(ds, row, {"human": ["yes"]})
    assert bad["human"] == "" and bad["comment"] == ""


def test_apply_form_dialog_and_audit():
    dialog = next(d for d in ui.DATASETS if d.name == "dialog")
    row = {"n": 1, "kind": "tutor", "human": {}, "comment": ""}
    form = {
        "responsiveness": ["yes"],
        "technical_correctness": ["no"],
        "grounding": ["maybe"],
    }
    human = ui.apply_form(dialog, row, form)["human"]
    assert human == {
        "responsiveness": "yes",
        "technical_correctness": "no",
        "grounding": "",
        "question_quality": "",
    }
    audit = next(d for d in ui.DATASETS if d.name == "audit")
    out = ui.apply_form(
        audit, {"n": 1, "human": ""}, {"human": ["missed"], "missed_keys": ["a:1, b:2"]}
    )
    assert out["human"] == "missed" and out["missed_keys"] == ["a:1", "b:2"]


def test_save_row_keeps_other_rows(tmp_path):
    path = tmp_path / "labels.jsonl"
    rows = [{"n": 1, "human": "", "extra": [1]}, {"n": 2, "human": "partial"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ui.save_row(path, {"n": 1, "human": "relevant", "extra": [1]})
    assert ui.read_rows(path) == [
        {"n": 1, "human": "relevant", "extra": [1]},
        {"n": 2, "human": "partial"},
    ]
    assert ui.is_done(ui.read_rows(path)[0]) and not ui.is_done(
        {"n": 3, "human": {"a": "yes", "b": ""}}
    )


def test_item_page_does_not_read_key_file(tmp_path):
    ds = ui.DATASETS[0]
    (tmp_path / "review_retrieval").mkdir()
    (tmp_path / ds.md).write_text(MD)
    (tmp_path / ds.labels).write_text(
        json.dumps({"n": 1, "id": "a", "human": "", "comment": ""}) + "\n"
    )
    (tmp_path / "review_retrieval/review_retrieval_key.jsonl").write_text(
        '{"judge": "SECRET_VERDICT"}\n'
    )
    page = ui.item_page(tmp_path, ds, None).decode()
    assert (
        "SECRET_VERDICT" not in page and "текст" in page and 'value="partial"' in page
    )


def test_md_to_html_renders_and_escapes_raw_html():
    out = ui.md_to_html(
        "## 1. Пара\n\n**A: yes**\n\n<script>x()</script>\n\n````text\n<b>код</b>\n````\n"
    )
    assert "<h2>" in out and "<strong>A: yes</strong>" in out
    assert "<script>" not in out and "<b>код</b>" not in out


def test_adjudication_task_explains_verdicts():
    box = ui.adjudication_task("## 1. Пара `x`\n\n**A: yes**  ·  **B: no**\n")
    assert (
        "разошлись" in box
        and "подходит — во фрагменте есть ответ" in box
        and "не подходит" in box
    )
    assert "согласны" in ui.adjudication_task("**A: no**  ·  **B: no**")
    assert ui.adjudication_task("без вердиктов") == ""


def test_adjudication_agreed_item_offers_both_right(tmp_path):
    ds = next(d for d in ui.DATASETS if d.name == "adjudication")
    (tmp_path / "crosscheck").mkdir()
    (tmp_path / ds.md).write_text(
        "# i\n\n## 1. x\n\n**A: no**  ·  **B: no**\n\n## 2. y\n\n**A: yes**  ·  **B: no**\n"
    )
    rows = [{"n": i, "id": str(i), "human": "", "comment": ""} for i in (1, 2)]
    (tmp_path / ds.labels).write_text("".join(json.dumps(r) + "\n" for r in rows))
    agreed = ui.item_page(tmp_path, ds, 1).decode()
    assert "Оба правы" in agreed and "Прав B" not in agreed and 'value="A"' in agreed
    split = ui.item_page(tmp_path, ds, 2).decode()
    assert "Прав A" in split and "Прав B" in split and "Оба правы" not in split
