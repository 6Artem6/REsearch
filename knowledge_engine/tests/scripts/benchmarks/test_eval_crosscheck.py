"""Перекрёстная проверка судьи: фикстуры с известным ответом, клиент Claude — мок."""

import json
from types import SimpleNamespace

import pytest

from knowledge_engine.scripts.benchmarks import eval_crosscheck as ec
from knowledge_engine.scripts.benchmarks import eval_review_ui as ui


def _msg(payload, stop="end_turn"):
    return SimpleNamespace(
        stop_reason=stop,
        content=[
            SimpleNamespace(type="text", text=json.dumps(payload, ensure_ascii=False))
        ],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def _corpus():
    return {
        "d1:0": {
            "key": "d1:0",
            "title": "B-Tree",
            "window_summary": "s",
            "text": "Страница B-Tree хранит ключи и ссылки.",
        },
        "d2:0": {
            "key": "d2:0",
            "title": "LSM",
            "window_summary": "",
            "text": "LSM-дерево пишет в memtable.",
        },
    }


def test_build_pairs_is_blind_and_seeded():
    questions = {
        "Q1": {
            "question": "как устроен B-Tree",
            "kind": "dialog",
            "source_trace": "t.md",
        }
    }
    pool = {"Q1": ["d1:0", "d2:0", "dX:9"]}
    a, missing = ec.build_pairs(questions, pool, _corpus(), lambda _: "prev", seed=42)
    b, _ = ec.build_pairs(questions, pool, _corpus(), lambda _: "prev", seed=42)
    assert [x["pair_id"] for x in a] == [x["pair_id"] for x in b]
    assert missing == ["dX:9"]
    text = json.dumps(a, ensure_ascii=False)
    for leak in ("relevant", "irrelevant", "profile", "v1_ce", "epoch", "Q1"):
        assert leak not in text
    assert a[0]["previous_turns"] == "prev"


def test_strict_schema_requires_all_fields():
    schema = ec.strict_schema(ec.TutorVerdict)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    ev = schema["$defs"]["Evidence"]
    assert ev["additionalProperties"] is False and set(ev["required"]) == {
        "field",
        "quote",
    }


def test_request_params_has_no_sampling_and_no_fallbacks():
    item = {
        "pair_id": "p",
        "qtype": "dialog",
        "query": "q",
        "previous_turns": "",
        "title": "t",
        "window_summary": "",
        "chunk_text": "c",
    }
    params = ec.request_params("retrieval", item, "claude-opus-5-5", "medium")
    assert "temperature" not in params and "fallbacks" not in params
    assert params["output_config"]["effort"] == "medium"
    assert params["output_config"]["format"]["type"] == "json_schema"


def test_parse_response_statuses():
    item = {"kind": "tutor"}
    ok = ec.parse_response(
        "retrieval",
        item,
        _msg(
            {
                "evidence_quote": "x",
                "verdict": "yes",
                "confidence": "high",
                "rationale": "р",
            }
        ),
    )
    assert ok["status"] == "ok" and ok["label"]["verdict"] == "yes"
    assert (
        ec.parse_response("retrieval", item, _msg({}, stop="refusal"))["status"]
        == "refusal"
    )
    assert (
        ec.parse_response("retrieval", item, _msg({"verdict": "maybe"}))["status"]
        == "invalid"
    )


def test_quote_found_normalizes_whitespace_case_quotes_and_ellipsis():
    src = "Страница  B-Tree\nхранит «ключи» и ссылки на дочерние страницы."
    assert ec.quote_found("страница b-tree хранит ключи", src)
    assert ec.quote_found("Страница B-Tree … дочерние страницы", src)
    assert not ec.quote_found("страница хранит значения", src)
    assert not ec.quote_found("", src)


def test_verify_retrieval_downgrades_unsupported_positive():
    item = {"chunk_text": "LSM-дерево пишет в memtable."}
    assert ec.verify_retrieval(
        item, {"verdict": "yes", "evidence_quote": "пишет в memtable"}
    ) == ("yes", "")
    assert ec.verify_retrieval(
        item, {"verdict": "yes", "evidence_quote": "B-Tree"}
    ) == ("no", "quote_not_found")
    assert ec.verify_retrieval(item, {"verdict": "partial", "evidence_quote": ""}) == (
        "no",
        "no_quote",
    )
    assert ec.verify_retrieval(item, {"verdict": "no", "evidence_quote": ""}) == (
        "no",
        "",
    )


def test_verify_dialog_needs_quotes_only_for_non_best():
    item = {"kind": "tutor", "payload": "Тьютор: индекс ускоряет запись. Вопрос?"}
    label = {
        "responsiveness": "yes",
        "technical_correctness": "no",
        "grounding": "yes",
        "question_quality": "no_question",
        "evidence": [
            {"field": "technical_correctness", "quote": "индекс ускоряет запись"}
        ],
    }
    assert ec.verify_dialog(item, label) == []
    label["grounding"] = "partial"
    assert ec.verify_dialog(item, label) == ["grounding"]


def test_run_sync_resumes_and_records(tmp_path):
    calls = []

    class Client:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                calls.append(kw)
                return _msg(
                    {
                        "evidence_quote": "",
                        "verdict": "no",
                        "confidence": "low",
                        "rationale": "р",
                    }
                )

    items = [
        {
            "pair_id": f"p{i}",
            "qtype": "lecture",
            "query": "q",
            "previous_turns": "",
            "title": "t",
            "window_summary": "",
            "chunk_text": "c",
        }
        for i in range(3)
    ]
    out = tmp_path / "claude_pairs.jsonl"
    stats = ec.run_sync("retrieval", items, out, Client(), "m", "low", workers=2)
    assert stats == {"ok": 3} and len(calls) == 3
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert {r["id"] for r in rows} == {"p0", "p1", "p2"} and rows[0]["usage"][
        "input_tokens"
    ] == 100


def test_compare_retrieval_known_answer():
    key = [
        {"pair_id": "a", "gemini": "relevant", "profiles": ["v0"]},
        {"pair_id": "b", "gemini": "irrelevant", "profiles": ["v0"]},
        {"pair_id": "c", "gemini": "partial", "profiles": ["v1"]},
        {"pair_id": "d", "gemini": "relevant", "profiles": ["v1"]},
    ]
    claude = {
        "a": {"claude": "yes"},
        "b": {"claude": "no"},
        "c": {"claude": "partial"},
        "d": {"claude": "no"},
    }
    res = ec.compare_retrieval(key, claude)
    assert res["three_class"]["agreement"] == pytest.approx(0.75)
    assert res["binary_yes"]["agreement"] == pytest.approx(0.75)
    assert res["per_profile_binary"]["v0"]["agreement"] == 1.0
    assert res["gemini_yes_share"] == 0.5 and res["claude_yes_share"] == 0.25


def test_recompute_retrieval_uses_pooled_metrics():
    selected = {"Q": {"v0": ["k1", "k2"], "v1": ["k2"]}}
    key = [
        {"pair_id": "1", "qid": "Q", "chunk": "k1", "gemini": "relevant"},
        {"pair_id": "2", "qid": "Q", "chunk": "k2", "gemini": "relevant"},
    ]
    claude = {"1": {"claude": "yes"}, "2": {"claude": "no"}}
    res = ec.recompute_retrieval(selected, key, claude, k=4)
    assert (
        res["gemini"]["v0"]["precision"] == 1.0
        and res["gemini"]["v1"]["precision"] == 1.0
    )
    assert (
        res["claude"]["v0"]["precision"] == 0.5
        and res["claude"]["v0"]["pooled_recall"] == 1.0
    )
    assert (
        res["claude"]["v1"]["precision"] == 0.0
        and res["claude"]["v1"]["noise_share"] == 1.0
    )


def test_recompute_dialog_best_share_per_epoch():
    key = [
        {
            "item_id": "x",
            "kind": "sub_concept_gap",
            "epoch": "E1",
            "gemini": {
                "own_grade": "correct",
                "agreement": "agree",
                "feedback_usefulness": "yes",
            },
        },
        {
            "item_id": "y",
            "kind": "sub_concept_gap",
            "epoch": "E1",
            "gemini": {
                "own_grade": "partial",
                "agreement": "disagree",
                "feedback_usefulness": "yes",
            },
        },
    ]
    claude = {
        "x": {
            "label": {
                "own_grade": "correct",
                "agreement": "disagree",
                "feedback_usefulness": "yes",
            }
        },
        "y": {
            "label": {
                "own_grade": "partial",
                "agreement": "disagree",
                "feedback_usefulness": "no",
            }
        },
    }
    res = ec.recompute_dialog(key, claude)
    assert res["sub_concept_gap.agreement.E1"] == {
        "n": 2,
        "gemini": 0.5,
        "claude": 0.0,
        "gemini_ok": 0.5,
        "claude_ok": 0.0,
    }
    assert res["sub_concept_gap.own_grade.E1"]["claude_ok"] == 1.0  # correct + partial
    assert res["sub_concept_gap.feedback_usefulness.E1"]["claude"] == 0.5


def test_adjudication_sample_and_score_blind():
    key = [{"pair_id": f"u{i}", "gemini": "irrelevant"} for i in range(5)]
    key += [{"pair_id": f"d{i}", "gemini": "relevant"} for i in range(5)]
    key += [{"pair_id": f"p{i}", "gemini": "partial"} for i in range(5)]
    key += [{"pair_id": f"a{i}", "gemini": "relevant"} for i in range(5)]
    verified = {
        k["pair_id"]: {
            "claude": {"u": "yes", "d": "partial", "p": "no", "a": "yes"}[
                k["pair_id"][0]
            ]
        }
        for k in key
    }
    picked = ec.sample_adjudication(key, verified, n_disagree=4, n_agree=2, seed=1)
    ids = [p["pair_id"] for p in picked]
    # строже — сначала d (relevant → partial меняет Precision), а не p (partial → no)
    assert sum(i[0] == "u" for i in ids) == 2 and sum(i[0] == "d" for i in ids) == 2
    assert sum(i[0] == "a" for i in ids) == 2 and not any(i[0] == "p" for i in ids)
    assert (
        ec.sample_adjudication(key, verified, n_disagree=4, n_agree=2, seed=1) == picked
    )
    assert all(
        set(p["A"]) == {"verdict"} and set(p["B"]) == {"verdict"} for p in picked
    )
    keyed = [{"n": i + 1, **p} for i, p in enumerate(picked)]
    labels = []
    for k in keyed:
        if k["A"]["verdict"] == k["B"]["verdict"]:
            h = (
                "neither"
                if k["n"] == min(x["n"] for x in keyed if x["pair_id"][0] == "a")
                else "A"
            )
        elif k["pair_id"][0] == "u":
            h = "A" if k["a_is"] == "gemini" else "B"  # прав Gemini
        else:
            h = "A" if k["a_is"] == "claude" else "B"  # прав Claude
        labels.append({"n": k["n"], "human": h})
    assert ec.score_adjudication(labels, keyed) == {
        "agreed_both_right": 1,
        "agreed_both_wrong": 1,
        "claude_right": 2,
        "gemini_right": 2,
    }


def test_api_history_turns_keeps_only_dialog_text():
    trace = (
        "## 2. API TURNS (Native Gemini History)\n"
        "- **Role: USER**\n```\n### CRITICAL_RULES_RECENCY\nправила\n### current_user_message\nпервый ответ\n```\n"
        '- **Role: MODEL**\n```\n{"technical_explanation": "объяснение 1", "follow_up_question": "вопрос 1"}\n```\n'
        "- **Role: USER**\n```\n### current_user_message\nвторой ответ\n```\n"
        '- **Role: MODEL**\n```\n{"technical_explanation": "объяснение 2", "follow_up_question": null}\n```\n'
        "## 3. CURRENT USER PAYLOAD\n### current_user_message\nтекущий\n"
    )
    out = ec.api_history_turns(trace, n_exchanges=1)
    assert out == "Learner: второй ответ\n\nTutor: объяснение 2"
    full = ec.api_history_turns(trace)
    assert "правила" not in full and "текущий" not in full and "вопрос 1" in full


def test_audit_summary_known_answer():
    key = [
        {"pair_id": "1", "qid": "A", "chunk": "k1", "gemini": "irrelevant"},
        {"pair_id": "2", "qid": "A", "chunk": "k2", "gemini": None},
        {"pair_id": "3", "qid": "B", "chunk": "k1", "gemini": None},
        {"pair_id": "4", "qid": "C", "chunk": "k3", "gemini": "partial"},
    ]
    verified = {
        "1": {"claude": "no"},
        "2": {"claude": "yes"},
        "3": {"claude": "partial"},
        "4": {"claude": "yes"},
    }
    res = ec.audit_summary(key, verified)
    assert res["A"]["verdict"] == "missed" and res["A"]["yes_outside_pool"] == ["k2"]
    assert res["B"]["verdict"] == "absent"
    assert res["C"]["verdict"] == "in_pool"


def test_e5_grading_cases():
    key = [
        {
            "item_id": "x",
            "file": "f1",
            "kind": "sub_concept_gap",
            "epoch": "E5",
            "gemini": {"own_grade": "incorrect"},
        },
        {
            "item_id": "y",
            "file": "f2",
            "kind": "sub_concept_gap",
            "epoch": "E4",
            "gemini": {"own_grade": "incorrect"},
        },
    ]
    claude = {
        k: {"label": {"own_grade": "partial", "agreement": "agree"}} for k in ("x", "y")
    }
    assert ec.e5_grading_cases(key, claude) == [
        {
            "file": "f1",
            "gemini": "incorrect",
            "claude": "partial",
            "claude_agreement": "agree",
        }
    ]


def test_claude_code_backend_command_and_parse():
    item = {
        "pair_id": "p",
        "qtype": "dialog",
        "query": "q",
        "previous_turns": "",
        "title": "t",
        "window_summary": "",
        "chunk_text": "c",
    }
    params = ec.request_params("retrieval", item, "claude-opus-5-5", "medium")
    cmd = ec.ClaudeCodeClient(binary="claude").command(params)
    assert (
        cmd[cmd.index("--tools") + 1] == ""
        and cmd[cmd.index("--setting-sources") + 1] == ""
    )
    assert (
        cmd[cmd.index("--model") + 1] == "claude-opus-5-5"
        and "--strict-mcp-config" in cmd
    )
    assert params["messages"][0]["content"] not in cmd  # пара идёт через stdin
    label = {
        "evidence_quote": "",
        "verdict": "no",
        "confidence": "low",
        "rationale": "р",
    }
    stdout = json.dumps(
        {
            "subtype": "success",
            "is_error": False,
            "stop_reason": "end_turn",
            "structured_output": label,
            "modelUsage": {
                "claude-opus-5-5": {
                    "inputTokens": 2,
                    "cacheCreationInputTokens": 900,
                    "outputTokens": 40,
                }
            },
        }
    )
    msg = ec.ClaudeCodeClient.to_message(stdout, "claude-opus-5-5")
    row = ec.parse_response("retrieval", item, msg)
    assert (
        row["status"] == "ok"
        and row["label"] == label
        and row["usage"] == {"input_tokens": 902, "output_tokens": 40}
    )
    with pytest.raises(RuntimeError):
        ec.ClaudeCodeClient.to_message(
            json.dumps({"subtype": "error_max_turns", "is_error": True}), "m"
        )


def test_run_sync_records_error_and_continues(tmp_path):
    class Client:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                raise RuntimeError("limit")

    item = {
        "pair_id": "p",
        "qtype": "lecture",
        "query": "q",
        "previous_turns": "",
        "title": "t",
        "window_summary": "",
        "chunk_text": "c",
    }
    stats = ec.run_sync(
        "retrieval", [item], tmp_path / "o.jsonl", Client(), "m", "low", workers=1
    )
    assert stats == {"error": 1}


def test_wilson_known_values():
    lo, hi = ec.wilson(10, 20)
    assert lo == pytest.approx(0.299, abs=1e-3) and hi == pytest.approx(0.701, abs=1e-3)
    assert ec.wilson(0, 0) == (0.0, 1.0)


def test_sample_strata_and_summary_known_answer():
    key = [
        {
            "pair_id": f"p{i}",
            "profiles": ["v0_vector"] + (["v4_prod"] if i % 2 else []),
            "gemini": "relevant" if i < 2 else "irrelevant",
        }
        for i in range(6)
    ]
    strata = ec.sample_strata(key, lambda k: k["profiles"], "pair_id", per=10, seed=1)
    assert len(strata["v0_vector"]) == 6 and strata["v4_prod"] == ["p1", "p3", "p5"]
    assert ec.sample_strata(
        key, lambda k: k["profiles"], "pair_id", per=2, seed=1
    ) == ec.sample_strata(key, lambda k: k["profiles"], "pair_id", per=2, seed=1)
    claude = {"p0": {"claude": "no"}, "p1": {"claude": "yes"}, "p3": {"claude": "yes"}}
    res = ec.strata_retrieval(strata, key, claude)
    assert (
        res["v0_vector"]["n"] == 3
        and res["v0_vector"]["gemini"] == 2
        and res["v0_vector"]["claude"] == 2
    )
    assert res["v4_prod"] == {**res["v4_prod"], "n": 2, "gemini": 1, "claude": 2}


def test_sliding_window_turns_takes_last_exchanges():
    window = "user: Дай материал.\ntutor: Лекция 1\n\nuser: Дай материал.\ntutor: Лекция 2 с примером WITH\n"
    out = ec.sliding_window_turns(window, n_exchanges=1)
    assert out == "Learner: Дай материал.\n\nTutor: Лекция 2 с примером WITH"
    assert ec.sliding_window_turns("") == ""


def test_clip_turn_keeps_tail_question():
    text = "а" * 2000 + " Какой вопрос?"
    out = ec._clip_turn(text)
    assert out.endswith("Какой вопрос?") and len(out) < 1500


# Интерфейс разметки раскрывает ключ и считает итог через score_adjudication.
def test_adjudication_result_only_when_complete(tmp_path):
    ds = next(d for d in ui.DATASETS if d.name == "adjudication")
    (tmp_path / "crosscheck").mkdir()
    (tmp_path / ds.md).write_text(
        "# intro\n\n## 1. `x`\n\nA: yes · B: no\n\n## 2. `y`\n\nA: no · B: no\n"
    )
    key = [
        {
            "n": 1,
            "pair_id": "x",
            "A": {"verdict": "yes"},
            "B": {"verdict": "no"},
            "a_is": "claude",
        },
        {
            "n": 2,
            "pair_id": "y",
            "A": {"verdict": "no"},
            "B": {"verdict": "no"},
            "a_is": "gemini",
        },
    ]
    (tmp_path / "crosscheck/adjudication_key.jsonl").write_text(
        "".join(json.dumps(k) + "\n" for k in key)
    )
    rows = [
        {"n": 1, "id": "x", "human": "A", "comment": ""},
        {"n": 2, "id": "y", "human": "", "comment": ""},
    ]
    (tmp_path / ds.labels).write_text("".join(json.dumps(r) + "\n" for r in rows))
    page = ui.item_page(tmp_path, ds, None).decode()
    assert "ключ раскрыт" not in page and "a_is" not in page
    assert not (tmp_path / "crosscheck/adjudication_result.json").exists()
    rows[1]["human"] = "A"
    (tmp_path / ds.labels).write_text("".join(json.dumps(r) + "\n" for r in rows))
    page = ui.item_page(tmp_path, ds, 1).decode()
    assert "прав Claude: <b>1</b>" in page and "согласны и правы: <b>1</b>" in page
    assert json.loads(
        (tmp_path / "crosscheck/adjudication_result.json").read_text()
    ) == {"agreed_both_right": 1, "claude_right": 1}
