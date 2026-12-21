r"""Сверка LLM-судьи с ручной разметкой и проверка расчёта метрик (без вызовов LLM).

Агент готовит выборки и считает; ручные метки (поле ``human``) ставит только
человек — скрипт их читает и никогда не меняет. Вердикты судьи и профили
лежат в отдельном ``*_key.jsonl``, в файл для разметки они не попадают.

Подкоманды (из корня репо, ``PYTHONPATH=.``):

  M=knowledge_engine.scripts.benchmarks.eval_review; E=knowledge_engine/.runs/eval

  # §2: 40 пар «запрос — чанк», поровну по профилям и по вердикту судьи, вслепую
  python -m $M sample-retrieval-review --run-dir $E/run1 \
      --eval-set $E/lecture_queries.jsonl --out-dir $E/review_retrieval

  # §3: слепая выборка обменов диалога (по 10 на тип, все эпохи, порядок перемешан)
  python -m $M export-dialog-review --dialog-dir $E/dialog --out-dir $E/review_dialog

  # после ручной разметки: совпадение, каппа Коэна, матрица ошибок, разбивка
  python -m $M review-agreement --kind retrieval --review-dir $E/review_retrieval
  python -m $M review-agreement --kind dialog --review-dir $E/review_dialog
  python -m $M disagreements --kind retrieval --review-dir $E/review_retrieval

  # §3: судья против оценщика тьютора (без ручных меток), например E5
  python -m $M disagreements --kind evaluator --dialog-dir $E/dialog --epoch E5 \
      --out-dir $E/review_dialog

  # §4: пошаговый расчёт Precision/Recall по запросам
  python -m $M explain-metrics --run-dir $E/run1 --eval-set $E/lecture_queries.jsonl \
      --profile v2_ca --n 3

  # разметка в браузере: http://127.0.0.1:8777 (пишет только поле human / comment)
  python -m $M serve --eval-dir $E

  # §4: запросы без релевантного в пуле — топ-20 векторов + топ-10 BM25 по корпусу (нужен Postgres)
  python -m $M audit-empty-pool --run-dir $E/run1 --eval-set $E/lecture_queries.jsonl \
      --out-dir $E/audit_empty_pool
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence, get_args

from knowledge_engine.scripts.benchmarks.eval_dialog_quality import (
    _SUMMARY_FIELDS,
    SCHEMAS,
    TRACES_DIR,
    _clip,
    build_payload,
    parse_exchange,
    pooled_metrics,
)

TRUST_THRESHOLD = 0.85
JUDGE_CLIP = 1800  # столько текста чанка видел судья в judge-retrieval
RETRIEVAL_LABELS = ("relevant", "partial", "irrelevant")
DEFAULT_PROFILES = ("v0_vector", "v2_ca", "ce_chain", "v1_ce")
DIALOG_KINDS = ("dense_material", "tutor", "sub_concept_gap")
BASELINE_CHUNKS = 123  # корпус дампа ke_postgres_20261218.dump


# --------------------------------------------------------------------------- io


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _pair_id(qid: str, key: str) -> str:
    return hashlib.sha1(f"{qid}|{key}".encode()).hexdigest()[:10]


def _refuse_overwrite_labels(path: Path) -> bool:
    """Не затирать файл, где человек уже начал разметку."""
    if not path.exists():
        return False
    for row in _read_jsonl(path):
        human = row.get("human")
        values = human.values() if isinstance(human, dict) else [human]
        if any(str(v or "").strip() for v in values):
            print(f"{path} уже содержит ручные метки — не перезаписываю")
            return True
    return False


def _load_run(
    run_dir: Path,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, str]]]:
    """selected по (вопрос, профиль) и тексты чанков по вопросу — как в judge-retrieval."""
    selected: dict[str, dict[str, list[str]]] = defaultdict(dict)
    texts: dict[str, dict[str, str]] = defaultdict(dict)
    for path in sorted(run_dir.glob("*.jsonl")):
        if path.name == "retrieval_judgements.jsonl":
            continue
        for r in _read_jsonl(path):
            selected[r["id"]][r["profile"]] = list(r.get("selected") or [])
            texts[r["id"]].update(r.get("selected_texts") or {})
    return selected, texts


def _load_labels(run_dir: Path) -> dict[str, dict[str, str]]:
    return {
        r["id"]: r["labels"]
        for r in _read_jsonl(run_dir / "retrieval_judgements.jsonl")
    }


def _load_questions(eval_set: Path) -> dict[str, dict[str, Any]]:
    return {q["id"]: q for q in _read_jsonl(eval_set)}


# --------------------------------------------------------------------------- statistics


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Каппа Коэна для номинальных меток; None, если согласие случайно ровно 1."""
    if len(a) != len(b) or not a:
        raise ValueError("нужны две непустые последовательности одной длины")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def agreement_block(judge: Sequence[str], human: Sequence[str]) -> dict[str, Any]:
    """Процент совпадений, каппа и матрица ошибок (строки — судья, столбцы — человек)."""
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for j, h in zip(judge, human):
        matrix[j][h] += 1
    kappa = cohen_kappa(judge, human)
    return {
        "n": len(judge),
        "agreement": sum(j == h for j, h in zip(judge, human)) / len(judge),
        "kappa": None if kappa is None else round(kappa, 3),
        "confusion": {j: dict(row) for j, row in matrix.items()},
    }


def _fmt_kappa(kappa: float | None) -> str:
    return "—" if kappa is None else f"{kappa:.2f}"


def _fmt_block(title: str, block: dict[str, Any]) -> list[str]:
    kappa = _fmt_kappa(block["kappa"])
    labels = sorted(
        {*block["confusion"], *(h for r in block["confusion"].values() for h in r)}
    )
    lines = [
        f"**{title}:** совпадение {100 * block['agreement']:.0f}% ({block['n']}), каппа {kappa}",
        "",
        "| судья \\ человек | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---" for _ in labels) + " |",
    ]
    for j in labels:
        row = block["confusion"].get(j, {})
        lines.append(
            f"| {j} | " + " | ".join(str(row.get(h, 0)) for h in labels) + " |"
        )
    return lines + [""]


# --------------------------------------------------------------------------- §2 retrieval sample


def retrieval_candidates(
    selected: dict[str, dict[str, list[str]]],
    labels: dict[str, dict[str, str]],
    profiles: Sequence[str],
    k: int,
) -> list[dict[str, Any]]:
    """Пары из топ-k профилей, размеченные судьёй; у пары — все профили, вернувшие её."""
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for qid, by_prof in selected.items():
        q_labels = labels.get(qid) or {}
        for prof in profiles:
            for key in (by_prof.get(prof) or [])[:k]:
                if key not in q_labels:
                    continue
                item = pairs.setdefault(
                    (qid, key),
                    {"qid": qid, "chunk": key, "judge": q_labels[key], "profiles": []},
                )
                item["profiles"].append(prof)
    return sorted(pairs.values(), key=lambda x: (x["qid"], x["chunk"]))


def stratified_retrieval_sample(
    candidates: list[dict[str, Any]], profiles: Sequence[str], n: int, seed: int
) -> list[dict[str, Any]]:
    """Ячейки профиль × {relevant, не relevant}; пара берётся один раз; порядок перемешан."""
    rng = random.Random(seed)
    cells: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        for prof in c["profiles"]:
            cells[(prof, c["judge"] == "relevant")].append(c)
    order = [(p, rel) for p in profiles for rel in (True, False)]
    for key in order:
        rng.shuffle(cells[key])
    picked: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    while len(picked) < n and any(cells[key] for key in order):
        for key in order:
            pool = cells[key]
            while pool and (pool[-1]["qid"], pool[-1]["chunk"]) in seen:
                pool.pop()
            if pool and len(picked) < n:
                c = pool.pop()
                seen.add((c["qid"], c["chunk"]))
                picked.append({**c, "sampled_for": key[0]})
    rng.shuffle(picked)
    return picked


_RETRIEVAL_RULES = """\
Правило (записано до разметки): чанк **relevant**, если содержит сведения, нужные
для ответа на запрос; **partial** — связанный фон или часть нужного; иначе
**irrelevant**. Пограничный случай — `partial` и комментарий в одну строку.

Заполняйте поле `human` в `review_retrieval_labels.jsonl` (`relevant` / `partial` /
`irrelevant`). Вердикты судьи и профили — в `review_retrieval_key.jsonl`: не
открывайте его до конца разметки. Текст чанка обрезан так же, как его видел судья.
"""


def cmd_sample_retrieval(args: argparse.Namespace) -> int:
    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "review_retrieval_labels.jsonl"
    if _refuse_overwrite_labels(labels_path):
        return 1
    profiles = tuple(args.profiles.split(","))
    selected, texts = _load_run(run_dir)
    questions = _load_questions(Path(args.eval_set))
    cands = retrieval_candidates(selected, _load_labels(run_dir), profiles, args.k)
    picked = stratified_retrieval_sample(cands, profiles, args.n, args.seed)
    md = ["# Ручная разметка релевантности чанков", "", _RETRIEVAL_RULES]
    label_rows, key_rows = [], []
    for i, c in enumerate(picked, 1):
        pid = _pair_id(c["qid"], c["chunk"])
        query = questions.get(c["qid"], {}).get("question", "")
        md += [
            f"## {i}. `{pid}`",
            "",
            "**Запрос:**",
            "",
            "```text",
            query.strip(),
            "```",
            "",
            "**Чанк:**",
            "",
            "```text",
            _clip(texts[c["qid"]].get(c["chunk"], ""), JUDGE_CLIP),
            "```",
            "",
        ]
        label_rows.append({"n": i, "id": pid, "human": "", "comment": ""})
        key_rows.append({"n": i, "id": pid, **c})
    (out_dir / "review_retrieval.md").write_text("\n".join(md), encoding="utf-8")
    _write_jsonl(labels_path, label_rows)
    _write_jsonl(out_dir / "review_retrieval_key.jsonl", key_rows)
    grid = Counter((c["sampled_for"], c["judge"] == "relevant") for c in picked)
    print(f"{len(picked)} пар (кандидатов {len(cands)}) → {out_dir}")
    for prof in profiles:
        print(
            f"  {prof:10s} relevant={grid[(prof, True)]} не relevant={grid[(prof, False)]}"
        )
    print(f"  вердикты судьи: {dict(Counter(c['judge'] for c in picked))}")
    return 0


# --------------------------------------------------------------------------- §3 dialog sample


def _field_options(kind: str) -> dict[str, tuple[tuple[str, ...], str]]:
    """Поля для ручной оценки: допустимые значения + описание из контракта судьи."""
    model = SCHEMAS[kind]
    names = [f for f, _ in _SUMMARY_FIELDS[kind]]
    if kind == "sub_concept_gap":
        names = ["own_grade", *names]
    out = {}
    for name in names:
        info = model.model_fields[name]
        out[name] = (tuple(get_args(info.annotation)), info.description or "")
    return out


def cmd_export_dialog(args: argparse.Namespace) -> int:
    dialog_dir, out_dir = Path(args.dialog_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "review_labels.jsonl"
    if _refuse_overwrite_labels(labels_path):
        return 1
    rows = [
        r for r in _read_jsonl(dialog_dir / "judgements.jsonl") if r.get("judgement")
    ]
    rng = random.Random(args.seed)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cells[(r["kind"], r["epoch"])].append(r)
    picked: list[dict[str, Any]] = []
    for kind in DIALOG_KINDS:
        keys = sorted(k for k in cells if k[0] == kind)
        for key in keys:
            rng.shuffle(cells[key])
        taken = 0
        while taken < args.per_kind and any(cells[k] for k in keys):
            for key in keys:
                if cells[key] and taken < args.per_kind:
                    picked.append(cells[key].pop())
                    taken += 1
    rng.shuffle(picked)
    md = [
        "# Ручная сверка судьи диалогов",
        "",
        "Эпоха, дата и вердикт судьи скрыты (ключ — `review_key.jsonl`, не открывать до "
        "конца разметки). Заполните `human` в `review_labels.jsonl` значениями из списка "
        "под каждым полем. Сначала запишите свои правила для полей.",
        "",
        "## Поля и допустимые значения",
        "",
    ]
    for kind in DIALOG_KINDS:
        md.append(f"**{kind}**")
        md.append("")
        for name, (opts, desc) in _field_options(kind).items():
            md.append(f"- `{name}` ∈ {' / '.join(opts)} — {desc}")
        md.append("")
    label_rows, key_rows = [], []
    for i, r in enumerate(picked, 1):
        ex = parse_exchange(TRACES_DIR / r["file"], r["kind"])
        fields = list(_field_options(r["kind"]))
        md += [
            f"## {i}. {r['kind']}",
            "",
            "```text",
            build_payload(ex) if ex else "(trace not found)",
            "```",
            "",
            "Поля: " + ", ".join(f"`{f}`" for f in fields),
            "",
        ]
        label_rows.append(
            {"n": i, "kind": r["kind"], "human": {f: "" for f in fields}, "comment": ""}
        )
        key_rows.append(
            {"n": i, "file": r["file"], "kind": r["kind"], "epoch": r["epoch"]}
        )
    (out_dir / "review.md").write_text("\n".join(md), encoding="utf-8")
    _write_jsonl(labels_path, label_rows)
    _write_jsonl(out_dir / "review_key.jsonl", key_rows)
    grid = Counter((r["kind"], r["epoch"]) for r in picked)
    print(f"{len(picked)} обменов → {out_dir}")
    for kind in DIALOG_KINDS:
        print(
            f"  {kind:16s} "
            + " ".join(f"{e}={n}" for (k, e), n in sorted(grid.items()) if k == kind)
        )
    return 0


# --------------------------------------------------------------------------- agreement


def _require_complete(labels: list[dict[str, Any]]) -> list[int]:
    missing = []
    for row in labels:
        human = row["human"]
        values = human.values() if isinstance(human, dict) else [human]
        if not all(str(v or "").strip() for v in values):
            missing.append(row["n"])
    return missing


def _best_label(kind: str, field: str) -> tuple[str, ...]:
    if field == "own_grade":
        return ("correct",)
    return dict(_SUMMARY_FIELDS[kind])[field]


def _binary(labels: Sequence[str]) -> list[str]:
    """Так считается Precision@4: relevant против всего остального."""
    return ["relevant" if x == "relevant" else "not" for x in labels]


def retrieval_agreement(
    labels: list[dict[str, Any]], key: list[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {k["id"]: k for k in key}
    judge = [by_id[r["id"]]["judge"] for r in labels]
    human = [str(r["human"]).strip() for r in labels]
    bad = sorted({h for h in human if h not in RETRIEVAL_LABELS})
    if bad:
        raise ValueError(f"недопустимые метки: {bad}")
    per_profile = {}
    for prof in sorted({p for k in key for p in k["profiles"]}):
        idx = [i for i, r in enumerate(labels) if prof in by_id[r["id"]]["profiles"]]
        if idx:
            j, h = _binary([judge[i] for i in idx]), _binary([human[i] for i in idx])
            per_profile[prof] = agreement_block(j, h)
    return {
        "three_class": agreement_block(judge, human),
        "binary_relevant": agreement_block(_binary(judge), _binary(human)),
        "per_profile_binary": per_profile,
    }


def dialog_agreement(
    labels: list[dict[str, Any]], key: list[dict[str, Any]], judgements: dict[str, Any]
) -> dict[str, Any]:
    by_n = {k["n"]: k for k in key}
    exact: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    best: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for row in labels:
        meta = by_n[row["n"]]
        verdict = judgements[meta["file"]]["judgement"]
        for field, value in row["human"].items():
            name = f"{meta['kind']}.{field}"
            j, h = str(verdict.get(field)), str(value).strip()
            exact[name][0].append(j)
            exact[name][1].append(h)
            good = _best_label(meta["kind"], field)
            best[name][0].append("best" if j in good else "other")
            best[name][1].append("best" if h in good else "other")
    all_j = [x for j, _ in exact.values() for x in j]
    all_h = [x for _, h in exact.values() for x in h]
    return {
        "overall_exact": agreement_block(all_j, all_h),
        "per_field_exact": {f: agreement_block(*v) for f, v in sorted(exact.items())},
        # README и EVALUATION считают «долю лучшей оценки» — именно это и сверяем.
        "per_field_best": {f: agreement_block(*v) for f, v in sorted(best.items())},
    }


def cmd_agreement(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    name = "review_retrieval" if args.kind == "retrieval" else "review"
    labels = _read_jsonl(review_dir / f"{name}_labels.jsonl")
    missing = _require_complete(labels)
    if missing:
        print(f"поле human заполнено не везде (пункты {missing}) — считать не буду")
        return 1
    key = _read_jsonl(review_dir / f"{name}_key.jsonl")
    if args.kind == "retrieval":
        res = retrieval_agreement(labels, key)
        headline = res["binary_relevant"]
        lines = ["# Сверка судьи релевантности", ""]
        lines += _fmt_block(
            "relevant / не relevant (как в Precision@4)", res["binary_relevant"]
        )
        lines += _fmt_block("Три класса", res["three_class"])
        lines += ["**По профилям (relevant / не relevant):**", ""]
        lines += [
            f"- {p}: {100 * b['agreement']:.0f}% ({b['n']}), каппа {_fmt_kappa(b['kappa'])}"
            for p, b in res["per_profile_binary"].items()
        ]
    else:
        judgements = {
            r["file"]: r
            for r in _read_jsonl(Path(args.dialog_dir) / "judgements.jsonl")
        }
        res = dialog_agreement(labels, key, judgements)
        headline = res["overall_exact"]
        lines = ["# Сверка судьи диалогов", ""]
        lines += _fmt_block("Все поля, точное совпадение", res["overall_exact"])
        lines += [
            "| Поле | N | Точное совпадение | Каппа | «Лучшая оценка» совпадает |",
            "| --- | --- | --- | --- | --- |",
        ]
        for f, b in res["per_field_exact"].items():
            bb = res["per_field_best"][f]
            lines.append(
                f"| {f} | {b['n']} | {100 * b['agreement']:.0f}% | {_fmt_kappa(b['kappa'])} "
                f"| {100 * bb['agreement']:.0f}% |"
            )
        lines.append("")
    verdict = (
        "доверять"
        if headline["agreement"] >= TRUST_THRESHOLD
        else "НЕ доверять — разобрать расхождения"
    )
    lines += [
        "",
        f"**Итог:** {100 * headline['agreement']:.0f}% — {verdict} (порог {TRUST_THRESHOLD:.0%}).",
    ]
    (review_dir / "agreement.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (review_dir / "agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- disagreements


def cmd_disagreements(args: argparse.Namespace) -> int:
    if args.kind == "evaluator":
        return _evaluator_disagreements(args)
    review_dir = Path(args.review_dir)
    md: list[str] = []
    if args.kind == "retrieval":
        labels = _read_jsonl(review_dir / "review_retrieval_labels.jsonl")
        key = {
            k["id"]: k for k in _read_jsonl(review_dir / "review_retrieval_key.jsonl")
        }
        for r in labels:
            k = key[r["id"]]
            if str(r["human"]).strip() and r["human"] != k["judge"]:
                md += [
                    f"## {r['n']}. `{r['id']}` — судья `{k['judge']}`, человек `{r['human']}`",
                    f"Профили: {', '.join(k['profiles'])}. Комментарий: {r.get('comment') or '—'}",
                    "",
                ]
    else:
        labels = _read_jsonl(review_dir / "review_labels.jsonl")
        key = {k["n"]: k for k in _read_jsonl(review_dir / "review_key.jsonl")}
        judgements = {
            r["file"]: r
            for r in _read_jsonl(Path(args.dialog_dir) / "judgements.jsonl")
        }
        for r in labels:
            meta = key[r["n"]]
            if args.epoch and meta["epoch"] != args.epoch:
                continue
            verdict = judgements[meta["file"]]["judgement"]
            diff = {
                f: (verdict.get(f), h)
                for f, h in r["human"].items()
                if str(h).strip() and str(h).strip() != str(verdict.get(f))
            }
            if diff:
                md += [
                    f"## {r['n']}. {meta['kind']} · {meta['epoch']} · `{meta['file']}`",
                    "",
                    *(
                        f"- `{f}`: судья `{j}`, человек `{h}`"
                        for f, (j, h) in diff.items()
                    ),
                    "",
                    f"Обоснование судьи: {verdict.get('rationale', '')}",
                    "",
                    f"Комментарий: {r.get('comment') or '—'}",
                    "",
                ]
    out = review_dir / "disagreements.md"
    out.write_text("\n".join(md or ["Расхождений нет."]) + "\n", encoding="utf-8")
    print(f"{out}: {sum(line.startswith('## ') for line in md)} расхождений")
    return 0


def _evaluator_disagreements(args: argparse.Namespace) -> int:
    """Судья против оценщика тьютора: человек решает, кто прав (поле who_right)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for r in _read_jsonl(Path(args.dialog_dir) / "judgements.jsonl")
        if r["kind"] == "sub_concept_gap"
        and r.get("judgement", {}).get("agreement") not in (None, "agree")
        and (not args.epoch or r["epoch"] == args.epoch)
    ]
    labels_path = out_dir / "evaluator_disagreements_labels.jsonl"
    if _refuse_overwrite_labels(labels_path):
        return 1
    md = [
        "# Судья против оценщика тьютора",
        "",
        "Для каждого случая решите в `evaluator_disagreements_labels.jsonl`, поле `human`: "
        "`judge` (прав судья) / `evaluator` (прав оценщик) / `both` / `neither`.",
        "",
    ]
    out_rows = []
    for i, r in enumerate(rows, 1):
        ex = parse_exchange(TRACES_DIR / r["file"], r["kind"])
        j = r["judgement"]
        md += [
            f"## {i}. {r['epoch']} · `{r['file']}`",
            "",
            "```text",
            build_payload(ex) if ex else "(trace not found)",
            "```",
            "",
            f"Судья: собственная оценка `{j.get('own_grade')}`, согласие `{j.get('agreement')}`.",
            "",
            f"Обоснование судьи: {j.get('rationale', '')}",
            "",
        ]
        out_rows.append({"n": i, "file": r["file"], "human": "", "comment": ""})
    (out_dir / "evaluator_disagreements.md").write_text("\n".join(md), encoding="utf-8")
    _write_jsonl(labels_path, out_rows)
    print(f"{len(rows)} случаев → {out_dir / 'evaluator_disagreements.md'}")
    return 0


# --------------------------------------------------------------------------- §4 explain metrics


_METRIC_RULES = (
    "Правила расчёта (pooled_metrics): релевантен только `relevant` (`partial` не входит ни в "
    "Precision, ни в шум); Precision и шум делятся на число реально возвращённых чанков "
    "(меньше k — делитель меньше; пусто при наличии релевантных — 0); если в пуле нет ни "
    "одного `relevant`, запрос не входит в Precision/Recall, а идёт в «пусто, когда "
    "релевантного нет»; итог профиля — среднее по запросам."
)


def cmd_explain_metrics(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    selected, _ = _load_run(run_dir)
    labels = _load_labels(run_dir)
    questions = _load_questions(Path(args.eval_set))
    answerable = sorted(
        qid
        for qid in selected
        if args.profile in selected[qid]
        and any(v == "relevant" for v in (labels.get(qid) or {}).values())
    )
    if args.query_ids:
        qids = args.query_ids.split(",")
    else:
        qids = sorted(
            random.Random(args.seed).sample(answerable, min(args.n, len(answerable)))
        )
    print(_METRIC_RULES, "\n")
    results = []
    for qid in qids:
        q_labels = labels.get(qid) or {}
        sel = selected[qid][args.profile]
        rel = sorted(k for k, v in q_labels.items() if v == "relevant")
        print(f"## {qid} · {args.profile}")
        print(f"Запрос: {_clip(questions.get(qid, {}).get('question', ''), 300)}")
        print(f"Пул: {len(q_labels)} чанков, relevant в пуле: {len(rel)}")
        for i, key in enumerate(sel[: args.k], 1):
            print(f"  {i}. {key}  метка судьи: {q_labels.get(key, '—')}")
        if len(sel) < args.k:
            print(f"  (вернул {len(sel)} из {args.k})")
        results.append((qid, pooled_metrics(sel, q_labels, args.k)))
        print()
    print("### Значения скрипта (сверить после расчёта на бумаге)")
    for qid, m in results:
        shown = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
        print(f"  {qid}: {shown}")
    agg: dict[str, list[float]] = defaultdict(list)
    for qid in selected:
        if args.profile in selected[qid] and qid in labels:
            for k, v in pooled_metrics(
                selected[qid][args.profile], labels[qid], args.k
            ).items():
                if k != "answerable":
                    agg[k].append(v)
    print(
        f"\nПрофиль целиком ({args.profile}): "
        + ", ".join(
            f"{k}={statistics.fmean(v):.2f} (N={len(v)})"
            for k, v in sorted(agg.items())
        )
        + f" — сверить с {run_dir / 'retrieval_judged_summary.md'}"
    )
    return 0


# --------------------------------------------------------------------------- §4 empty pool audit

_TOKEN_RE = re.compile(r"\w{2,}", re.U)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def bm25_rank(
    query: str, docs: Sequence[str], top: int, k1: float = 1.5, b: float = 0.75
) -> list[tuple[int, float]]:
    """Okapi BM25 по корпусу в памяти: (индекс документа, оценка), лучшие первыми."""
    toks = [tokenize(d) for d in docs]
    n = len(toks)
    avgdl = sum(map(len, toks)) / n if n else 0.0
    df = Counter(t for doc in toks for t in set(doc))
    scores = []
    for i, doc in enumerate(toks):
        tf = Counter(doc)
        s = 0.0
        for term in set(tokenize(query)):
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += (
                idf
                * tf[term]
                * (k1 + 1)
                / (tf[term] + k1 * (1 - b + b * len(doc) / (avgdl or 1)))
            )
        if s > 0:
            scores.append((i, s))
    return sorted(scores, key=lambda x: -x[1])[:top]


def cosine_rank(
    query_vec: Sequence[float], vectors: Sequence[Sequence[float]], top: int
) -> list[tuple[int, float]]:
    def norm(v: Sequence[float]) -> float:
        return math.sqrt(sum(x * x for x in v)) or 1.0

    qn = norm(query_vec)
    scored = [
        (i, sum(a * b for a, b in zip(query_vec, v)) / (qn * norm(v)))
        for i, v in enumerate(vectors)
    ]
    return sorted(scored, key=lambda x: -x[1])[:top]


def _load_corpus(cutoff: str | None) -> list[dict[str, Any]]:
    """Чанки rag_chunks текущей модели эмбеддингов (Postgres); cutoff — исключить новее."""
    from sqlalchemy import create_engine, text

    from knowledge_engine.src.config.settings import (
        EMBED_MODEL,
        POSTGRES_SQLALCHEMY_SYNC_DSN,
    )

    sql = (
        "SELECT payload, embedding::text AS emb FROM rag_chunks WHERE embed_model = :m"
    )
    params: dict[str, Any] = {"m": EMBED_MODEL}
    if cutoff:
        sql += " AND created_at <= :cutoff"
        params["cutoff"] = cutoff
    with create_engine(POSTGRES_SQLALCHEMY_SYNC_DSN).connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    corpus = []
    for r in rows:
        p = r["payload"] if isinstance(r["payload"], dict) else json.loads(r["payload"])
        corpus.append(
            {
                "key": f"{p.get('doc_id')}:{int(p.get('chunk_index') or 0)}",
                "title": p.get("title") or p.get("source_title") or "",
                "text": p.get("chunk_text") or "",
                "window_summary": p.get("window_summary") or "",
                "vector": json.loads(r["emb"]),
            }
        )
    return corpus


def audit_query(
    question: str,
    corpus: list[dict[str, Any]],
    embed: Callable[[list[str]], list[list[float]]],
    pool_labels: dict[str, str],
    top_vec: int = 20,
    top_kw: int = 10,
) -> dict[str, Any]:
    vec = embed([question])[0]
    by_vec = cosine_rank(vec, [c["vector"] for c in corpus], top_vec)
    by_kw = bm25_rank(question, [f"{c['title']}\n{c['text']}" for c in corpus], top_kw)

    def row(i: int, score: float) -> dict[str, Any]:
        key = corpus[i]["key"]
        return {
            "key": key,
            "score": round(score, 3),
            "in_pool": key in pool_labels,
            "judge": pool_labels.get(key),
        }

    return {
        "vector": [row(i, s) for i, s in by_vec],
        "keyword": [row(i, s) for i, s in by_kw],
    }


def cmd_audit_empty_pool(args: argparse.Namespace) -> int:
    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "audit_empty_pool_labels.jsonl"
    if _refuse_overwrite_labels(labels_path):
        return 1
    labels = _load_labels(run_dir)
    questions = _load_questions(Path(args.eval_set))
    empty = sorted(
        qid
        for qid, lab in labels.items()
        if lab
        and not any(v == "relevant" for v in lab.values())
        and questions.get(qid, {}).get("kind", "dialog") != "lecture"
    )
    qids = sorted(random.Random(args.seed).sample(empty, min(args.n, len(empty))))
    corpus = _load_corpus(args.cutoff)
    if len(corpus) != BASELINE_CHUNKS:
        print(
            f"ВНИМАНИЕ: в корпусе {len(corpus)} чанков, в дампе замеров {BASELINE_CHUNKS} (--cutoff)"
        )
    from knowledge_engine.src.shared.ml_runtime.bge_m3_embed import embed_texts_bge_m3

    by_key = {c["key"]: c for c in corpus}
    md = [
        "# Аудит запросов без релевантного чанка в пуле",
        "",
        f"{len(empty)} таких запросов среди реплик, проверяется {len(qids)} (seed {args.seed}); "
        f"корпус {len(corpus)} чанков. Для каждого решите в `audit_empty_pool_labels.jsonl`: "
        "`absent` — в корпусе ответа нет; `missed` — ответ есть, но его не нашёл ни один профиль "
        "(ключи таких чанков — в `missed_keys`).",
        "",
    ]
    out_rows = []
    for i, qid in enumerate(qids, 1):
        res = audit_query(
            questions[qid]["question"],
            corpus,
            embed_texts_bge_m3,
            labels[qid],
            args.top_vec,
            args.top_kw,
        )
        md += [
            f"## {i}. {qid}",
            "",
            "```text",
            questions[qid]["question"].strip(),
            "```",
            "",
        ]
        for name, title in (
            ("vector", f"Топ-{args.top_vec} по векторам"),
            ("keyword", f"Топ-{args.top_kw} BM25"),
        ):
            md += [f"**{title}** (в пуле: метка судьи)", ""]
            md += [
                f"{j}. `{r['key']}` {r['score']} — {by_key[r['key']]['title'][:70]}"
                + (f" · в пуле: {r['judge']}" if r["in_pool"] else "")
                for j, r in enumerate(res[name], 1)
            ]
            md.append("")
        unseen = {r["key"] for r in res["vector"] + res["keyword"] if not r["in_pool"]}
        md += ["<details><summary>Тексты чанков вне пула</summary>", ""]
        for key in sorted(unseen):
            md += [
                f"**{key}** — {by_key[key]['title'][:90]}",
                "",
                "```text",
                _clip(by_key[key]["text"], 800),
                "```",
                "",
            ]
        md += ["</details>", ""]
        out_rows.append(
            {"n": i, "id": qid, "human": "", "missed_keys": [], "comment": "", **res}
        )
    (out_dir / "audit_empty_pool.md").write_text("\n".join(md), encoding="utf-8")
    _write_jsonl(labels_path, out_rows)
    print(f"{len(qids)} запросов → {out_dir / 'audit_empty_pool.md'}")
    return 0


# --------------------------------------------------------------------------- cli


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample-retrieval-review")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--eval-set", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    d = sub.add_parser("export-dialog-review")
    d.add_argument("--dialog-dir", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--per-kind", type=int, default=10)
    d.add_argument("--seed", type=int, default=11)
    a = sub.add_parser("review-agreement")
    a.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    a.add_argument("--review-dir", required=True)
    a.add_argument("--dialog-dir", default="knowledge_engine/.runs/eval/dialog")
    g = sub.add_parser("disagreements")
    g.add_argument(
        "--kind", choices=("retrieval", "dialog", "evaluator"), required=True
    )
    g.add_argument("--review-dir", default="")
    g.add_argument("--dialog-dir", default="knowledge_engine/.runs/eval/dialog")
    g.add_argument("--out-dir", default="")
    g.add_argument("--epoch", default="")
    x = sub.add_parser("explain-metrics")
    x.add_argument("--run-dir", required=True)
    x.add_argument("--eval-set", required=True)
    x.add_argument("--profile", required=True)
    x.add_argument("--query-ids", default="")
    x.add_argument("--n", type=int, default=3)
    x.add_argument("--seed", type=int, default=42)
    x.add_argument("--k", type=int, default=4)
    e = sub.add_parser("audit-empty-pool")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--eval-set", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--n", type=int, default=8)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--top-vec", type=int, default=20)
    e.add_argument("--top-kw", type=int, default=10)
    e.add_argument(
        "--cutoff",
        default="2026-12-19 08:50:00+00",
        help="исключить чанки новее (корпус замеров = дамп 18.12); пусто — весь корпус",
    )
    w = sub.add_parser("serve", help="локальный веб-интерфейс разметки (127.0.0.1)")
    w.add_argument("--eval-dir", default="knowledge_engine/.runs/eval")
    w.add_argument("--port", type=int, default=8777)
    args = p.parse_args()
    if args.cmd == "serve":
        from knowledge_engine.scripts.benchmarks.eval_review_ui import serve

        serve(Path(args.eval_dir), args.port)
        return 0
    handlers = {
        "sample-retrieval-review": cmd_sample_retrieval,
        "export-dialog-review": cmd_export_dialog,
        "review-agreement": cmd_agreement,
        "disagreements": cmd_disagreements,
        "explain-metrics": cmd_explain_metrics,
        "audit-empty-pool": cmd_audit_empty_pool,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
