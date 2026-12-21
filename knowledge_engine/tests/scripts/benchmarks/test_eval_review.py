"""Сверка судьи и расчёт метрик: фикстуры с заранее известным ответом."""

import argparse
import json

import pytest

from knowledge_engine.scripts.benchmarks import eval_review as er
from knowledge_engine.scripts.benchmarks.eval_dialog_quality import pooled_metrics

LABELS = {"a": "relevant", "b": "partial", "c": "irrelevant", "d": "relevant"}


def test_pooled_metrics_full_top_k():
    m = pooled_metrics(["a", "b", "c", "x"], LABELS, k=4)
    # 1 relevant из 4 возвращённых; из 2 relevant в пуле найден 1; шум — только irrelevant.
    assert m == {
        "answerable": True,
        "precision": 0.25,
        "pooled_recall": 0.5,
        "noise_share": 0.25,
    }


def test_pooled_metrics_fewer_than_k_divides_by_returned():
    m = pooled_metrics(["a", "d"], LABELS, k=4)
    assert (
        m["precision"] == 1.0 and m["pooled_recall"] == 1.0 and m["noise_share"] == 0.0
    )


def test_pooled_metrics_empty_answer_with_relevant_is_zero():
    m = pooled_metrics([], LABELS, k=4)
    assert m["precision"] == 0.0 and m["pooled_recall"] == 0.0


def test_pooled_metrics_nothing_relevant_goes_to_empty_metric():
    labels = {"b": "partial", "c": "irrelevant"}
    assert pooled_metrics([], labels, k=4) == {
        "answerable": False,
        "empty_when_nothing_relevant": 1.0,
    }
    assert pooled_metrics(["c"], labels, k=4)["empty_when_nothing_relevant"] == 0.0


def test_cohen_kappa_known_values():
    # Классический пример: po = 0.7, pe = 0.5 → κ = 0.4.
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert er.cohen_kappa(a, b) == pytest.approx(0.4)
    assert er.cohen_kappa(["y", "n"], ["y", "n"]) == pytest.approx(1.0)
    assert er.cohen_kappa(["y", "y"], ["y", "y"]) is None  # согласие случайно ровно 1


def test_agreement_block_confusion_rows_are_judge():
    block = er.agreement_block(
        ["relevant", "relevant", "not"], ["relevant", "not", "not"]
    )
    assert block["agreement"] == pytest.approx(2 / 3)
    assert block["confusion"] == {
        "relevant": {"relevant": 1, "not": 1},
        "not": {"not": 1},
    }


def _run_fixture(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for qi in range(6):
        qid = f"Q{qi}"
        for prof in ("p1", "p2"):
            keys = [f"{qid}-{prof}-{i}" for i in range(4)]
            rows.append(
                {
                    "id": qid,
                    "profile": prof,
                    "selected": keys,
                    "selected_texts": {
                        k: f"text {qid} #{i}" for i, k in enumerate(keys)
                    },
                }
            )
    by_prof: dict[str, list] = {}
    for r in rows:
        by_prof.setdefault(r["profile"], []).append(r)
    for prof, rs in by_prof.items():
        (run / f"{prof}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    judg = []
    for qi in range(6):
        labels = {}
        for r in rows:
            if r["id"] == f"Q{qi}":
                for i, k in enumerate(r["selected"]):
                    labels[k] = "relevant" if i < 2 else "irrelevant"
        judg.append({"id": f"Q{qi}", "labels": labels, "n_pool": len(labels)})
    (run / "retrieval_judgements.jsonl").write_text(
        "".join(json.dumps(j) + "\n" for j in judg)
    )
    eval_set = tmp_path / "q.jsonl"
    eval_set.write_text(
        "".join(
            json.dumps({"id": f"Q{i}", "question": f"вопрос {i}"}) + "\n"
            for i in range(6)
        )
    )
    return run, eval_set


def test_sample_retrieval_is_balanced_and_blind(tmp_path):
    run, eval_set = _run_fixture(tmp_path)
    out = tmp_path / "review"
    args = argparse.Namespace(
        run_dir=str(run),
        eval_set=str(eval_set),
        out_dir=str(out),
        n=8,
        seed=1,
        k=4,
        profiles="p1,p2",
    )
    assert er.cmd_sample_retrieval(args) == 0
    key = er._read_jsonl(out / "review_retrieval_key.jsonl")
    assert len(key) == 8 and len({k["id"] for k in key}) == 8
    grid = {(k["sampled_for"], k["judge"] == "relevant") for k in key}
    assert grid == {("p1", True), ("p1", False), ("p2", True), ("p2", False)}
    assert sum(k["judge"] == "relevant" for k in key) == 4
    md = (out / "review_retrieval.md").read_text()
    labels = er._read_jsonl(out / "review_retrieval_labels.jsonl")
    assert "p1" not in md and "irrelevant`" not in md.split("## 1.")[1]
    assert all(set(r) == {"n", "id", "human", "comment"} for r in labels)
    # Повторная выборка с тем же seed даёт тот же набор.
    (out / "review_retrieval_labels.jsonl").unlink()
    er.cmd_sample_retrieval(args)
    assert er._read_jsonl(out / "review_retrieval_key.jsonl") == key


def test_sample_refuses_to_overwrite_human_labels(tmp_path):
    run, eval_set = _run_fixture(tmp_path)
    out = tmp_path / "review"
    out.mkdir()
    (out / "review_retrieval_labels.jsonl").write_text(
        json.dumps({"n": 1, "id": "x", "human": "relevant"}) + "\n"
    )
    args = argparse.Namespace(
        run_dir=str(run),
        eval_set=str(eval_set),
        out_dir=str(out),
        n=4,
        seed=1,
        k=4,
        profiles="p1,p2",
    )
    assert er.cmd_sample_retrieval(args) == 1


def test_agreement_refuses_incomplete_and_counts_complete(tmp_path):
    key = [
        {"n": 1, "id": "a", "judge": "relevant", "profiles": ["p1"]},
        {"n": 2, "id": "b", "judge": "irrelevant", "profiles": ["p1", "p2"]},
        {"n": 3, "id": "c", "judge": "partial", "profiles": ["p2"]},
    ]
    (tmp_path / "review_retrieval_key.jsonl").write_text(
        "".join(json.dumps(k) + "\n" for k in key)
    )
    labels = [
        {"n": 1, "id": "a", "human": "relevant"},
        {"n": 2, "id": "b", "human": ""},
        {"n": 3, "id": "c", "human": "irrelevant"},
    ]
    path = tmp_path / "review_retrieval_labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in labels))
    args = argparse.Namespace(kind="retrieval", review_dir=str(tmp_path), dialog_dir="")
    assert er.cmd_agreement(args) == 1
    labels[1]["human"] = "partial"
    path.write_text("".join(json.dumps(r) + "\n" for r in labels))
    assert er.cmd_agreement(args) == 0
    res = json.loads((tmp_path / "agreement.json").read_text())
    assert res["three_class"]["agreement"] == pytest.approx(1 / 3)
    # Бинарно (relevant / не relevant) все три совпадают.
    assert res["binary_relevant"]["agreement"] == pytest.approx(1.0)
    assert res["per_profile_binary"]["p2"]["n"] == 2


def test_bm25_and_cosine_rank():
    docs = ["vacuum frees dead tuples", "gil switch interval", "vacuum vacuum bloat"]
    ranked = er.bm25_rank("vacuum bloat", docs, top=3)
    assert [i for i, _ in ranked] == [2, 0]
    assert er.cosine_rank([1.0, 0.0], [[0.0, 1.0], [1.0, 0.1]], top=1)[0][0] == 1


def test_audit_query_marks_pool_membership():
    corpus = [
        {
            "key": "d1:0",
            "title": "GIL",
            "text": "gil switch interval",
            "vector": [1.0, 0.0],
        },
        {
            "key": "d2:0",
            "title": "Vacuum",
            "text": "vacuum bloat",
            "vector": [0.0, 1.0],
        },
    ]
    res = er.audit_query(
        "vacuum", corpus, lambda texts: [[0.0, 1.0]], {"d1:0": "irrelevant"}, 2, 2
    )
    assert res["vector"][0] == {
        "key": "d2:0",
        "score": 1.0,
        "in_pool": False,
        "judge": None,
    }
    assert res["vector"][1]["judge"] == "irrelevant"
    assert [r["key"] for r in res["keyword"]] == ["d2:0"]
