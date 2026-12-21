"""Запись прогона и таблицы отчёта: фикстуры с известным ответом, без БД и моделей."""

import csv
import json

import pytest

from knowledge_engine.scripts.benchmarks import eval_report as er


def _summary():
    strata_d = {}
    for e in er.EPOCHS:
        early = e in ("E1", "E2")
        strata_d[f"tutor.technical_correctness.{e}"] = {
            "n": 5,
            "gemini": 1.0,
            "claude": 0.2 if early else 0.8,
        }
        strata_d[f"dense_material.technical_correctness.{e}"] = {
            "n": 5,
            "gemini": 1.0,
            "claude": 0.0,
        }
        strata_d[f"sub_concept_gap.agreement.{e}"] = {
            "n": 5,
            "gemini": 1.0,
            "claude": 1.0,
        }
    return {
        "retrieval": {
            "binary": {"n": 10, "agreement": 0.9, "kappa": 0.7},
            "three_class": {"n": 10, "agreement": 0.8, "kappa": 0.5, "confusion": {}},
            "yes_share": {"gemini": 0.2, "claude": 0.1},
            "self": {"n": 2, "agreement": 1.0, "kappa": 1.0},
            "strata": {
                "v0_vector": {"n": 20, "gemini": 0, "claude": 0},
                "v4_prod": {"n": 20, "gemini": 5, "claude": 3},
            },
        },
        "dialog": {
            "per_field": {
                "tutor.grounding": {"n": 10, "exact": 0.5, "best": 0.6},
                "tutor.responsiveness": {"n": 30, "exact": 0.3, "best": 0.4},
            },
            "self_vs_cross": {
                "n_fields": 8,
                "self_exact": 0.75,
                "cross_exact": 0.5,
                "self_best": 0.75,
                "cross_best": 0.5,
            },
            "strata": strata_d,
            "lecture_empty": {
                "E1": {"n": 5, "gemini": 4, "claude": 4},
                "E2": {"n": 5, "gemini": 0, "claude": 0},
            },
            "e5_incorrect_cases": [],
        },
    }


def test_render_epochs_groups_and_intervals():
    table = er.render_epochs(_summary())
    assert (
        "| Лекции без материала (`empty`) | E1: 4 из 5 | E2: 0 из 5 | 4 из 5 → 0 из 5 |"
        in table
    )
    # тьютор: E1–E2 = 2/10, E3–E5 = 12/15
    assert "E1–E2: 20% [6–51]" in table and "E3–E5: 80% [55–93]" in table


def test_render_agreement_weights_fields_by_n():
    table = er.render_agreement(_summary())
    # (0.5·10 + 0.3·30) / 40 = 35%; «лучшая»: (0.6·10 + 0.4·30) / 40 = 45%
    assert "| 40 | 35% | — |" in table and "| 40 | 45% | — |" in table
    assert "| 8 | 75% | — |" in table and "Gemini 20%, Claude 10%" in table


def test_render_retrieval_strata():
    assert (
        "| `v4_prod` | 20 | 25% [11–47] | 15% [5–36] |"
        in er.render_retrieval_strata(_summary())
    )


def test_replace_block_keeps_text_and_requires_markers():
    doc = "до\n<!-- render-report:x -->\nстарое\n<!-- /render-report:x -->\nпосле\n"
    out = er.replace_block(doc, "x", "| новая |")
    assert out.startswith("до\n<!-- render-report:x -->\n") and out.endswith(
        "<!-- /render-report:x -->\nпосле\n"
    )
    assert "старое" not in out and "| новая |" in out
    assert er.replace_block(out, "x", "| новая |") == out  # идемпотентно
    with pytest.raises(KeyError):
        er.replace_block("нет маркеров", "x", "y")


def test_dialog_self_vs_cross_known_answer():
    key = {
        "i": {
            "kind": "sub_concept_gap",
            "gemini": {
                "own_grade": "correct",
                "agreement": "agree",
                "feedback_usefulness": "yes",
            },
        }
    }
    lab1 = {
        "own_grade": "correct",
        "agreement": "disagree",
        "feedback_usefulness": "yes",
    }
    lab2 = {
        "own_grade": "correct",
        "agreement": "disagree",
        "feedback_usefulness": "partial",
    }
    res = er.dialog_self_vs_cross(
        {"i": {"status": "ok", "label": lab1}},
        {"i": {"status": "ok", "label": lab2}},
        key,
    )
    assert res == {
        "n_fields": 3,
        "self_exact": 0.667,
        "cross_exact": 0.667,
        "self_best": 0.667,
        "cross_best": 0.667,
    }


def test_lecture_empty_by_epoch_counts_sample_only():
    key = {
        "a": {
            "kind": "dense_material",
            "epoch": "E1",
            "gemini": {"material_relevance": "empty"},
        },
        "b": {
            "kind": "dense_material",
            "epoch": "E2",
            "gemini": {"material_relevance": "relevant"},
        },
        "c": {
            "kind": "dense_material",
            "epoch": "E1",
            "gemini": {"material_relevance": "empty"},
        },
    }
    claude = {
        k: {"label": {"material_relevance": "empty" if k == "a" else "relevant"}}
        for k in key
    }
    res = er.lecture_empty_by_epoch({"a", "b"}, key, claude)
    assert res == {
        "E1": {"n": 1, "gemini": 1, "claude": 1},
        "E2": {"n": 1, "gemini": 0, "claude": 0},
    }


def test_results_log_replaces_same_name(tmp_path):
    path = tmp_path / "log.csv"
    row = {f: "" for f in er.RESULTS_LOG_FIELDS}
    er.append_results_log(path, {**row, "name": "a", "claude_calls": 1})
    er.append_results_log(path, {**row, "name": "b", "claude_calls": 2})
    er.append_results_log(path, {**row, "name": "a", "claude_calls": 3})
    rows = list(csv.DictReader(path.open()))
    assert [(r["name"], r["claude_calls"]) for r in rows] == [("b", "2"), ("a", "3")]


def test_claude_usage_skips_verified_and_sums(tmp_path):
    (tmp_path / "claude_pairs.jsonl").write_text(
        json.dumps(
            {"status": "ok", "usage": {"input_tokens": 1000, "output_tokens": 100}}
        )
        + "\n"
    )
    (tmp_path / "claude_pairs_verified.jsonl").write_text(
        json.dumps({"status": "ok", "usage": {"input_tokens": 9, "output_tokens": 9}})
        + "\n"
    )
    (tmp_path / "manifest_runs.jsonl").write_text(
        json.dumps(
            {
                "kind": "retrieval",
                "model": "m",
                "effort": "medium",
                "mode": "claude-code",
                "rubric_sha1": "x",
            }
        )
        + "\n"
    )
    u = er.claude_usage(tmp_path)
    assert (
        u["calls"] == 1
        and u["input_tokens"] == 1000
        and u["usd_api_equivalent"] == pytest.approx(0.01)
    )
    assert u["models"] == ["m (effort medium)"] and u["backends"] == {"claude-code": 1}


def test_git_state_ignores_docs_and_untracked(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "code.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("a\n")
    git("add", ".")
    git("commit", "-qm", "init")
    (tmp_path / "README.md").write_text("b\n")
    (tmp_path / "plan.md").write_text("new\n")
    assert er.git_state(tmp_path)["dirty"] is False
    (tmp_path / "code.py").write_text("x = 2\n")
    assert er.git_state(tmp_path) | {"sha": ""} == {
        "sha": "",
        "dirty": True,
        "dirty_code_files": 1,
    }
