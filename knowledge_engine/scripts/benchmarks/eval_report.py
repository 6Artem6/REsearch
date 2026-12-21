r"""Фиксация прогона перекрёстной проверки и таблицы EVALUATION.md из JSON.

``record-run`` собирает из ``.runs/eval/crosscheck`` (вне git) всё, на чём держатся
цифры отчёта, в ``knowledge_engine/docs/eval/`` (в git):

- ``manifest.json``: git SHA, модели, хеши рубрик, промпта, дампа, набора запросов и выборок, seed, флаги профилей, расход Claude;
- ``summary.json``: сводные числа, из которых строятся таблицы;
- ``claude_labels_{retrieval,dialog}.jsonl``: метки без текстов чанков и обменов, только id, вердикты и цитаты;
- строка в ``results_log.csv``: журнал прогонов.

``render-report`` читает только ``docs/eval/summary.json`` и перестраивает блоки
EVALUATION.md между маркерами ``<!-- render-report:NAME -->`` … ``<!-- /render-report:NAME -->``;
текст вокруг не трогает. ``--check`` — только проверить, что таблицы актуальны.

  M=knowledge_engine.scripts.benchmarks.eval_report
  PYTHONPATH=. ./.venv/bin/python -m $M record-run --name crosscheck-2026-12-21
  PYTHONPATH=. ./.venv/bin/python -m $M render-report [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from knowledge_engine.scripts.benchmarks.eval_crosscheck import (
    GEMINI_TO_CLAUDE,
    PRICE_IN,
    PRICE_OUT,
    RUBRIC_DIR,
    _best,
    _latest,
    dialog_fields,
    wilson,
)
from knowledge_engine.scripts.benchmarks.eval_review import (
    BASELINE_CHUNKS,
    _read_jsonl,
    _write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_DIR = REPO_ROOT / "knowledge_engine" / ".runs" / "eval"
DOCS_EVAL = RUBRIC_DIR  # knowledge_engine/docs/eval
EVALUATION_MD = REPO_ROOT / "knowledge_engine" / "docs" / "EVALUATION.md"
EPOCHS = ("E1", "E2", "E3", "E4", "E5")

# Сравнение объединённых эпох: (подпись, поле, ранние, поздние). Группы выбраны по
# ключевым коммитам из §3; на 5 обменах в ячейке отдельные эпохи слишком шумные.
EPOCH_GROUPS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Тьютор: техническая корректность", "tutor.technical_correctness", ("E1", "E2"), ("E3", "E4", "E5")),
    ("Лекция: техническая корректность", "dense_material.technical_correctness", ("E1", "E2", "E3"), ("E4", "E5")),
    ("Оценщик: согласие с ним", "sub_concept_gap.agreement", ("E1",), ("E2", "E3", "E4")),
    ("Оценщик: согласие с ним", "sub_concept_gap.agreement", ("E2", "E3", "E4"), ("E5",)),
)  # fmt: skip
RESULTS_LOG_FIELDS = (
    "date",
    "name",
    "git_sha",
    "dirty",
    "judge_claude",
    "n_pairs",
    "n_dialogs",
    "retrieval_binary_agreement",
    "retrieval_kappa",
    "retrieval_self_agreement",
    "dialog_exact_agreement",
    "dialog_self_agreement",
    "claude_calls",
    "tokens_in",
    "tokens_out",
    "usd_api_equivalent",
)


# --------------------------------------------------------------------------- manifest


def sha1_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state(root: Path = REPO_ROOT) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True
        ).stdout.strip()

    # Для воспроизводимости важен код: документы (*.md, docs/) и неотслеживаемые файлы не в счёт.
    status = run(
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        ".",
        ":!*.md",
        ":!knowledge_engine/docs",
    )
    dirty = [line for line in status.splitlines() if line.strip()]
    return {
        "sha": run("rev-parse", "HEAD"),
        "dirty": bool(dirty),
        "dirty_code_files": len(dirty),
    }


def model_ids() -> dict[str, Any]:
    from knowledge_engine.src.config import settings

    return {
        "embed": f"{settings.EMBED_MODEL}@{settings.EMBED_MODEL_REVISION}",
        "cross_encoder": settings.RAG_CROSS_ENCODER_MODEL,
    }


def claude_usage(cc_dir: Path) -> dict[str, Any]:
    """Все вызовы Claude по сырым файлам (без *_verified); стоимость — эквивалент цен API."""
    calls: Counter = Counter()
    tin = tout = 0
    for path in sorted(cc_dir.glob("*claude*.jsonl")):
        if path.stem.endswith("_verified"):
            continue
        for r in _read_jsonl(path):
            calls[r.get("status", "?")] += 1
            tin += r.get("usage", {}).get("input_tokens", 0)
            tout += r.get("usage", {}).get("output_tokens", 0)
    runs = (
        _read_jsonl(cc_dir / "manifest_runs.jsonl")
        if (cc_dir / "manifest_runs.jsonl").exists()
        else []
    )
    return {
        "calls": sum(calls.values()),
        "status": dict(calls),
        "input_tokens": tin,
        "output_tokens": tout,
        "usd_api_equivalent": round((tin * PRICE_IN + tout * PRICE_OUT) / 1e6, 2),
        "models": sorted({f"{r['model']} (effort {r['effort']})" for r in runs}),
        "backends": dict(Counter(r["mode"] for r in runs)),
        "rubric_sha1_used": sorted({f"{r['kind']}:{r['rubric_sha1']}" for r in runs}),
    }


def build_manifest(
    name: str, eval_dir: Path, git: dict[str, Any], models: dict[str, Any]
) -> dict[str, Any]:
    cc = eval_dir / "crosscheck"
    judgements = _read_jsonl(eval_dir / "dialog" / "judgements.jsonl")
    profiles = eval_dir / "run1" / "profiles.json"
    return {
        "name": name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": git,
        "models": {
            **models,
            "generator": sorted(
                {r["generator_model"] for r in judgements if r.get("generator_model")}
            ),
            "judge_gemini": sorted(
                {r["judge_model"] for r in judgements if r.get("judge_model")}
            ),
            "judge_claude": claude_usage(cc)["models"],
        },
        "hashes": {
            "rubric_retrieval": sha1_file(RUBRIC_DIR / "rubric_retrieval.md"),
            "rubric_dialog": sha1_file(RUBRIC_DIR / "rubric_dialog.md"),
            "prompt_code": sha1_file(Path(__file__).with_name("eval_crosscheck.py")),
            "db_dump": sha1_file(eval_dir / "ke_postgres_20261218.dump"),
            "eval_set": sha1_file(eval_dir / "lecture_queries.jsonl"),
            "pairs_export": sha1_file(cc / "pairs.jsonl"),
            "dialogs_export": sha1_file(cc / "dialogs.jsonl"),
            "sample_retrieval_ids": sha1_file(cc / "sample_retrieval_ids.txt"),
            "sample_dialog_ids": sha1_file(cc / "sample_dialog_ids.txt"),
        },
        "corpus_chunks": BASELINE_CHUNKS,
        "seeds": {
            "export_shuffle": 42,
            "strata": 42,
            "self_consistency": 7,
            "adjudication": 42,
        },
        "profiles": json.loads(profiles.read_text()) if profiles.exists() else {},
        "claude_usage": claude_usage(cc),
    }


# --------------------------------------------------------------------------- summary


def dialog_self_vs_cross(
    first: dict[str, dict[str, Any]],
    repeat: dict[str, dict[str, Any]],
    key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Согласие Claude с собой и с Gemini на одних и тех же полях повторно размеченных обменов."""
    same = cross = best_same = best_cross = n = 0
    for i, r in repeat.items():
        if r.get("status") != "ok" or first.get(i, {}).get("status") != "ok":
            continue
        k = key[i]
        for f in dialog_fields(k["kind"]):
            good = _best(k["kind"], f)
            x, y, g = first[i]["label"][f], r["label"][f], k["gemini"].get(f)
            n += 1
            same += x == y
            cross += x == g
            best_same += (x in good) == (y in good)
            best_cross += (x in good) == (g in good)
    if not n:
        return {"n_fields": 0}
    return {
        "n_fields": n,
        "self_exact": round(same / n, 3),
        "cross_exact": round(cross / n, 3),
        "self_best": round(best_same / n, 3),
        "cross_best": round(best_cross / n, 3),
    }


def lecture_empty_by_epoch(
    sampled: set[str], key: dict[str, dict[str, Any]], claude: dict[str, dict[str, Any]]
) -> dict[str, dict[str, int]]:
    """Лекции с пустым материалом (material_relevance = empty) по эпохам: Gemini и Claude."""
    out: dict[str, dict[str, int]] = {}
    for i in sorted(sampled):
        k = key[i]
        if k["kind"] != "dense_material" or i not in claude:
            continue
        cell = out.setdefault(k["epoch"], {"n": 0, "gemini": 0, "claude": 0})
        cell["n"] += 1
        cell["gemini"] += k["gemini"].get("material_relevance") == "empty"
        cell["claude"] += claude[i]["label"].get("material_relevance") == "empty"
    return dict(sorted(out.items()))


def build_summary(cc: Path) -> dict[str, Any]:
    def load(name: str) -> Any:
        return json.loads((cc / name).read_text())

    dkey = {r["item_id"]: r for r in _read_jsonl(cc / "dialogs_key.jsonl")}
    first_d = _latest(cc / "claude_dialogs.jsonl")
    strata_d = load("sample_dialog_strata.json")
    sampled = {i for ids in strata_d.values() for i in ids}
    cmp_r = load("compare_retrieval.json")
    cmp_d = load("compare_dialog.json")
    return {
        "retrieval": {
            "binary": {k: cmp_r["binary_yes"][k] for k in ("n", "agreement", "kappa")},
            "three_class": {
                k: cmp_r["three_class"][k]
                for k in ("n", "agreement", "kappa", "confusion")
            },
            "yes_share": {
                "gemini": cmp_r["gemini_yes_share"],
                "claude": cmp_r["claude_yes_share"],
            },
            "self": {
                k: load("self_consistency_retrieval.json")[k]
                for k in ("n", "agreement", "kappa")
            },
            "strata": load("strata_retrieval.json"),
        },
        "dialog": {
            "per_field": {
                f: {
                    "n": x["n"],
                    "exact": x["agreement"],
                    "best": cmp_d["per_field_best"][f]["agreement"],
                }
                for f, x in cmp_d["per_field_exact"].items()
            },
            "self_vs_cross": dialog_self_vs_cross(
                first_d, _latest(cc / "claude_dialogs_repeat.jsonl"), dkey
            ),
            "strata": load("strata_dialog.json"),
            "lecture_empty": lecture_empty_by_epoch(sampled, dkey, first_d),
            "e5_incorrect_cases": cmp_d.get("e5_incorrect_cases", []),
        },
    }


def export_labels(cc: Path, out: Path) -> tuple[int, int]:
    """Метки Claude без текстов чанков и обменов: id, вердикты, цитаты (≤ 30 слов) и обоснования."""
    pkey = {r["pair_id"]: r for r in _read_jsonl(cc / "pairs_key.jsonl")}
    raw = _latest(cc / "claude_pairs.jsonl")
    rows_r = []
    for v in _read_jsonl(cc / "claude_pairs_verified.jsonl"):
        k, lab = pkey[v["id"]], raw[v["id"]]["label"]
        rows_r.append(
            {
                "pair_id": v["id"],
                "query_id": k["qid"],
                "chunk": k["chunk"],
                "profiles": k["profiles"],
                "gemini": GEMINI_TO_CLAUDE.get(k["gemini"], k["gemini"]),
                "claude": v["claude"],
                "claude_raw": v["claude_raw"],
                "confidence": lab["confidence"],
                "quote": lab["evidence_quote"],
                "rationale": lab["rationale"],
            }
        )
    dkey = {r["item_id"]: r for r in _read_jsonl(cc / "dialogs_key.jsonl")}
    rows_d = []
    for v in _read_jsonl(cc / "claude_dialogs_verified.jsonl"):
        k, lab = dkey[v["id"]], v["label"]
        rows_d.append(
            {
                "item_id": v["id"],
                "trace": k["file"],
                "kind": k["kind"],
                "epoch": k["epoch"],
                "gemini": k["gemini"],
                "claude": {f: lab.get(f) for f in dialog_fields(k["kind"])},
                "evidence": lab.get("evidence", []),
                "rationale": lab.get("rationale", ""),
            }
        )
    _write_jsonl(out / "claude_labels_retrieval.jsonl", rows_r)
    _write_jsonl(out / "claude_labels_dialog.jsonl", rows_d)
    return len(rows_r), len(rows_d)


def results_log_row(
    manifest: dict[str, Any], summary: dict[str, Any], n_pairs: int, n_dialogs: int
) -> dict[str, Any]:
    r, d, u = (
        summary["retrieval"],
        summary["dialog"]["self_vs_cross"],
        manifest["claude_usage"],
    )
    return {
        "date": manifest["created_at"][:10],
        "name": manifest["name"],
        "git_sha": manifest["git"]["sha"][:12],
        "dirty": int(manifest["git"]["dirty"]),
        "judge_claude": "; ".join(manifest["models"]["judge_claude"]),
        "n_pairs": n_pairs,
        "n_dialogs": n_dialogs,
        "retrieval_binary_agreement": round(r["binary"]["agreement"], 3),
        "retrieval_kappa": r["binary"]["kappa"],
        "retrieval_self_agreement": round(r["self"]["agreement"], 3),
        "dialog_exact_agreement": d.get("cross_exact"),
        "dialog_self_agreement": d.get("self_exact"),
        "claude_calls": u["calls"],
        "tokens_in": u["input_tokens"],
        "tokens_out": u["output_tokens"],
        "usd_api_equivalent": u["usd_api_equivalent"],
    }


def append_results_log(path: Path, row: dict[str, Any]) -> None:
    """Журнал прогонов: строка с тем же name заменяется, иначе дописывается."""
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    rows = [r for r in rows if r["name"] != row["name"]] + [
        {k: row[k] for k in RESULTS_LOG_FIELDS}
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULTS_LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)


def cmd_record_run(args: argparse.Namespace) -> int:
    eval_dir, out = Path(args.eval_dir), Path(args.out_dir)
    cc = eval_dir / "crosscheck"
    out.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.name, eval_dir, git_state(), model_ids())
    summary = build_summary(cc)
    n_pairs, n_dialogs = export_labels(cc, out)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    append_results_log(
        out / "results_log.csv", results_log_row(manifest, summary, n_pairs, n_dialogs)
    )
    u = manifest["claude_usage"]
    print(
        f"{args.name}: git {manifest['git']['sha'][:12]}{' (+незакоммиченное)' if manifest['git']['dirty'] else ''}; "
        f"меток {n_pairs} пар / {n_dialogs} обменов; Claude {u['calls']} вызовов, "
        f"{u['input_tokens'] / 1e6:.2f}M вход / {u['output_tokens'] / 1e6:.2f}M выход (≈${u['usd_api_equivalent']} по ценам API)"
    )
    print(
        f"→ {out}/manifest.json, summary.json, claude_labels_*.jsonl, results_log.csv"
    )
    return 0


# --------------------------------------------------------------------------- render


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% [{100 * lo:.0f}–{100 * hi:.0f}]" if n else "—"


def _group(
    strata: dict[str, Any], field: str, epochs: Sequence[str], judge: str
) -> tuple[int, int]:
    cells = [strata[f"{field}.{e}"] for e in epochs if f"{field}.{e}" in strata]
    n = sum(c["n"] for c in cells)
    return round(sum(c[judge] * c["n"] for c in cells)), n


def _span(epochs: Sequence[str]) -> str:
    return epochs[0] if len(epochs) == 1 else f"{epochs[0]}–{epochs[-1]}"


def render_agreement(s: dict[str, Any]) -> str:
    r, d = s["retrieval"], s["dialog"]["self_vs_cross"]
    allf = s["dialog"]["per_field"]
    n_all = sum(x["n"] for x in allf.values())
    exact_all = (
        sum(x["exact"] * x["n"] for x in allf.values()) / n_all if n_all else None
    )
    best_all = sum(x["best"] * x["n"] for x in allf.values()) / n_all if n_all else None
    return "\n".join(
        [
            "| Что сравнивается | N | Совпадение | Каппа |",
            "| --- | --- | --- | --- |",
            f"| Релевантность, Claude ↔ Gemini: relevant / не relevant | {r['binary']['n']} | {_pct(r['binary']['agreement'])} | {r['binary']['kappa']:.2f} |",
            f"| Релевантность, Claude ↔ Gemini: три класса | {r['three_class']['n']} | {_pct(r['three_class']['agreement'])} | {r['three_class']['kappa']:.2f} |",
            f"| Релевантность, Claude ↔ Claude (повтор 10%) | {r['self']['n']} | {_pct(r['self']['agreement'])} | {r['self']['kappa']:.2f} |",
            f"| Диалоги, Claude ↔ Gemini: все поля, точное значение | {n_all} | {_pct(exact_all)} | — |",
            f"| Диалоги, Claude ↔ Gemini: все поля, «лучшая оценка или нет» | {n_all} | {_pct(best_all)} | — |",
            f"| Диалоги, Claude ↔ Claude (повтор 10%), точное значение | {d.get('n_fields', 0)} | {_pct(d.get('self_exact'))} | — |",
            f"| Диалоги, Claude ↔ Gemini на тех же полях | {d.get('n_fields', 0)} | {_pct(d.get('cross_exact'))} | — |",
            "",
            f"Доля `yes` среди пар выборки: Gemini {_pct(r['yes_share']['gemini'])}, Claude {_pct(r['yes_share']['claude'])}.",
        ]
    )


def render_retrieval_strata(s: dict[str, Any]) -> str:
    lines = [
        "| Версия (профиль) | N пар из топ-4 | relevant: Gemini | relevant: Claude [95% ДИ] |",
        "| --- | --- | --- | --- |",
    ]
    for prof, x in s["retrieval"]["strata"].items():
        lines.append(
            f"| `{prof}` | {x['n']} | {_ci(x['gemini'], x['n'])} | {_ci(x['claude'], x['n'])} |"
        )
    return "\n".join(lines)


def render_epochs(s: dict[str, Any]) -> str:
    strata, empty = s["dialog"]["strata"], s["dialog"]["lecture_empty"]
    lines = [
        "| Что | Ранние эпохи (Claude) | Поздние эпохи (Claude) | Gemini: ранние → поздние |",
        "| --- | --- | --- | --- |",
    ]
    early, late = ("E1",), tuple(e for e in EPOCHS if e != "E1" and e in empty)
    ec = sum(empty[e]["claude"] for e in early if e in empty), sum(
        empty[e]["n"] for e in early if e in empty
    )
    lc, ln = sum(empty[e]["claude"] for e in late), sum(empty[e]["n"] for e in late)
    eg = sum(empty[e]["gemini"] for e in early if e in empty)
    lg = sum(empty[e]["gemini"] for e in late)
    lines.append(
        f"| Лекции без материала (`empty`) | {_span(early)}: {ec[0]} из {ec[1]} | {_span(late)}: {lc} из {ln} "
        f"| {eg} из {ec[1]} → {lg} из {ln} |"
    )
    for title, field, a, b in EPOCH_GROUPS:
        ka, na = _group(strata, field, a, "claude")
        kb, nb = _group(strata, field, b, "claude")
        ga, _ = _group(strata, field, a, "gemini")
        gb, _ = _group(strata, field, b, "gemini")
        lines.append(
            f"| {title} | {_span(a)}: {_ci(ka, na)} | {_span(b)}: {_ci(kb, nb)} "
            f"| {_pct(ga / na if na else None)} → {_pct(gb / nb if nb else None)} |"
        )
    return "\n".join(lines)


BLOCKS = {
    "crosscheck-agreement": render_agreement,
    "crosscheck-retrieval-strata": render_retrieval_strata,
    "crosscheck-epochs": render_epochs,
}


def replace_block(doc: str, name: str, body: str) -> str:
    """Заменить содержимое между маркерами блока; без маркеров — ошибка, а не тихий пропуск."""
    pattern = re.compile(
        rf"(<!-- render-report:{re.escape(name)} -->\n)(.*?)(<!-- /render-report:{re.escape(name)} -->)",
        re.S,
    )
    if not pattern.search(doc):
        raise KeyError(f"в документе нет маркеров блока {name}")
    note = (
        "<!-- таблица генерируется: eval_report render-report, не править руками -->\n"
    )
    return pattern.sub(
        lambda m: m.group(1) + note + body.rstrip() + "\n" + m.group(3), doc, count=1
    )


def render_document(doc: str, summary: dict[str, Any]) -> str:
    for name, fn in BLOCKS.items():
        doc = replace_block(doc, name, fn(summary))
    return doc


def cmd_render_report(args: argparse.Namespace) -> int:
    doc_path = Path(args.doc)
    summary = json.loads((Path(args.out_dir) / "summary.json").read_text())
    old = doc_path.read_text(encoding="utf-8")
    new = render_document(old, summary)
    if args.check:
        print(
            "таблицы актуальны"
            if new == old
            else "таблицы устарели: запустите render-report"
        )
        return 0 if new == old else 1
    doc_path.write_text(new, encoding="utf-8")
    print(
        f"{doc_path}: {'обновлено' if new != old else 'без изменений'} ({', '.join(BLOCKS)})"
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record-run")
    r.add_argument("--name", required=True)
    r.add_argument("--eval-dir", default=str(EVAL_DIR))
    r.add_argument("--out-dir", default=str(DOCS_EVAL))
    g = sub.add_parser("render-report")
    g.add_argument("--out-dir", default=str(DOCS_EVAL))
    g.add_argument("--doc", default=str(EVALUATION_MD))
    g.add_argument("--check", action="store_true")
    args = p.parse_args()
    return {"record-run": cmd_record_run, "render-report": cmd_render_report}[args.cmd](
        args
    )


if __name__ == "__main__":
    raise SystemExit(main())
