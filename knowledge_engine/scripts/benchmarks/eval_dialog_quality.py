r"""Оценка качества тьютора и RAG по эпохам проекта (LLM-судья, flash-lite).

Источник — ``logs/session_traces/*/turn_*_<kind>_exchange.md`` (полные обмены с
LLM: payload с материалом + ответ модели). Обмен относится к эпохе по
``Response timestamp``; выборка стратифицирована (kind × epoch).

Судья — ``EVAL_JUDGE_MODEL`` (по умолчанию gemini-3.1-flash-lite): не модель-
генератор (тьютор работал на 3.5-flash-lite), без fallback на неё. Квота —
общий учёт ``gemini_quota_state.json`` (490 RPD / 14 RPM на модель).

Подкоманды (из корня репо):

  # сколько обменов в выборке, без вызовов LLM
  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_dialog_quality \
      judge --out-dir knowledge_engine/.runs/eval/dialog --per-cell 12 --dry-run

  # судья (докатывается: уже оценённые файлы пропускаются) + сводка
  ... judge --out-dir knowledge_engine/.runs/eval/dialog --per-cell 12
  ... summarize --out-dir knowledge_engine/.runs/eval/dialog

  # входы исторических лекций -> eval-set для eval_retrieval (повтор на текущем коде)
  ... export-queries --out knowledge_engine/.runs/eval/lecture_queries.jsonl

  # релевантность чанков, выбранных профилями eval_retrieval (1 вызов на вопрос)
  ... judge-retrieval --run-dir knowledge_engine/.runs/eval/run1 \
      --eval-set knowledge_engine/.runs/eval/lecture_queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
TRACES_DIR = REPO_ROOT / "logs" / "session_traces"
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-3.1-flash-lite")
# 14 RPM локальный потолок flash-lite → не чаще раза в ~5 с.
JUDGE_MIN_INTERVAL_SEC = 60.0 / 12.0

# Эпохи = ключевые коммиты тьютора/retrieval (начало эпохи включительно).
EPOCHS: list[tuple[str, str, str]] = [
    ("E1", "2026-08-23", "c74af26 drill-контракты, vector intent routing"),
    ("E2", "2026-09-04", "deced6b FSM, поведение тьютора, пусто вместо мусора"),
    (
        "E3",
        "2026-09-13",
        "8ee0f24/460a610 Clean/DDA, pgvector, Control Axis, Grounding Gate",
    ),
    (
        "E4",
        "2026-09-21",
        "1a5a1eb/ff3af9c execution plan, hybrid memory, dialog RAG rerank, 5 scopes",
    ),
    (
        "E5",
        "2026-11-03",
        "af9bf4b непустые explain-ходы; живые прогоны на копиях курсов eval_copy_*",
    ),
]
KINDS = ("dense_material", "tutor", "sub_concept_gap")

_TS_RE = re.compile(
    r"\*\*Response timestamp:\*\*\s*(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})"
)
_MODEL_RE = re.compile(r"\*\*Model:\*\*\s*(\S+)")
_SECTION_RE = re.compile(r"^### (\S[^\n]*)\n(.*?)(?=^### |^## |\Z)", re.M | re.S)
_MATERIAL_RE = re.compile(r"=== НАЧАЛО МАТЕРИАЛА ===(.*?)=== КОНЕЦ МАТЕРИАЛА ===", re.S)
_CITE_RE = re.compile(r"\[([RS])(\d+)\]")
_FALLBACK_MARK = "Локальный конспект не найден"
_JUDGE_LABEL_RE = re.compile(r"\*\*Chat label:\*\*\s*eval_judge")
_KIND_RE = re.compile(r"^turn_(\d+)_(.+)_exchange\.md$")
_IN_TOK_RE = re.compile(r"\*\*Total Estimated Input Tokens:\*\*\s*(\d+)")
_OUT_TOK_RE = re.compile(r"\*\*Estimated Output Tokens:\*\*\s*(\d+)")
_SYS_LEN_RE = re.compile(r"## 1\. SYSTEM INSTRUCTION \(Len: (\d+) sym\)")
_PAYLOAD_LEN_RE = re.compile(r"## 3\. CURRENT USER PAYLOAD / DELTA \(Len: (\d+) sym\)")
_FINISH_RE = re.compile(r"\*\*Finish reason:\*\*\s*(\S+)")


# --------------------------------------------------------------------------- parse


@dataclass
class Exchange:
    path: Path
    kind: str
    date: str
    model: str
    sections: dict[str, str]
    output: dict[str, Any]
    material: str = ""
    epoch: str = ""
    skip_reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def _epoch_for(date: str) -> str:
    current = ""
    for name, start, _ in EPOCHS:
        if date >= start:
            current = name
    return current


def _parse_output(text: str) -> dict[str, Any]:
    tail = text.split("## 5. MODEL OUTPUT", 1)[-1]
    # Трейс оборачивает ответ оградой длиннее вложенных блоков кода (```` при ```
    # внутри lecture_body) — закрывающая ограда той же длины.
    m = re.search(r"(`{3,})(?:json)?\n(.*)\n\1", tail, re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(2))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_exchange(path: Path, kind: str) -> Exchange | None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ts = _TS_RE.search(text)
    if not ts:
        return None
    # Последнее вхождение раздела побеждает: payload идёт после system/history.
    sections = {
        m.group(1).strip(): m.group(2).strip() for m in _SECTION_RE.finditer(text)
    }
    mat = _MATERIAL_RE.search(text)
    model = _MODEL_RE.findall(text)
    ex = Exchange(
        path=path,
        kind=kind,
        date=ts.group(1),
        model=model[-1] if model else "",
        sections=sections,
        output=_parse_output(text),
        material=(mat.group(1).strip() if mat else ""),
    )
    ex.epoch = _epoch_for(ex.date)
    ex.skip_reason = _skip_reason(ex, text)
    return ex


def _skip_reason(ex: Exchange, text: str) -> str:
    # Вызовы самого судьи тоже пишутся в session_traces — исключаем явно.
    if _JUDGE_LABEL_RE.search(text):
        return "eval_judge_trace"
    if not ex.epoch:
        return "before_E1"
    if not ex.output:
        return "output_not_json"
    # Тестовые артефакты (pytest / smoke): фиктивная нода cur-1:n1, title=Test.
    if re.search(r":cur-1:n\d", text):
        return "test_artifact"
    title = (ex.sections.get("node_title") or _node_meta(ex).get("title") or "").strip()
    if title.lower() in {"test", ""} and ex.kind != "tutor":
        return "test_artifact"
    if ex.kind == "sub_concept_gap" and not (
        ex.sections.get("last_tutor_question") and ex.sections.get("user_message")
    ):
        return "no_question_or_answer"
    if ex.kind == "tutor" and not ex.sections.get("current_user_message"):
        return "no_user_message"
    return ""


def _node_meta(ex: Exchange) -> dict[str, Any]:
    raw = ex.sections.get("node_metadata", "")
    out: dict[str, Any] = {"concepts": []}
    for line in raw.splitlines():
        if line.startswith("title:"):
            out["title"] = line.split(":", 1)[1].strip()
        elif line.startswith("- ") and "concepts_started" not in out:
            out["concepts"].append(line[2:].strip())
        elif line.startswith("[") and out["concepts"]:
            out["concepts_started"] = True
    return out


def collect(kinds: tuple[str, ...] = KINDS) -> list[Exchange]:
    out: list[Exchange] = []
    for kind in kinds:
        for p in sorted(TRACES_DIR.glob(f"*/turn_*_{kind}_exchange.md")):
            ex = parse_exchange(p, kind)
            if ex is not None:
                out.append(ex)
    return out


def _clip(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + "\n…[truncated]"


def _strip_subconcept_tag(text: str) -> str:
    return re.sub(r"\[subconcept_id=[^\]]*\]", "", text or "").strip()


# --------------------------------------------------------------------------- contracts

Label3 = Literal["yes", "partial", "no"]


class LectureJudgement(BaseModel):
    """Оценка лекции (dense_material) и её RAG-материала."""

    rationale: str = Field(
        description="2-4 sentences in Russian: key evidence for the verdicts below.",
    )
    """ RU: обоснование судьи (по-русски), пишется до вердиктов. """
    material_relevance: Literal["relevant", "partial", "off_topic", "empty"] = Field(
        description=(
            "Is RAG MATERIAL about the node topic and its core concepts? "
            "'empty' if material is absent or a 'not found' placeholder."
        ),
    )
    """ RU: насколько RAG-материал относится к теме ноды. """
    material_noise: Label3 = Field(
        description="'yes' if a substantial share of the material is off-topic or duplicated.",
    )
    """ RU: есть ли в материале заметная доля шума/дублей. """
    groundedness: Label3 = Field(
        description=(
            "Are the lecture's factual claims supported by RAG MATERIAL? "
            "'yes' = all key claims supported; 'no' = key claims absent from material."
        ),
    )
    """ RU: опирается ли лекция на материал (faithfulness). """
    citation_integrity: Literal["yes", "partial", "no", "no_citations"] = Field(
        description=(
            "Do [R*] markers sit on sentences that the cited RAG MATERIAL chunk supports? "
            "Ignore [S*] and [code-*]: they point to a registry not shown here."
        ),
    )
    """ RU: честность цитат. """
    concept_coverage: Label3 = Field(
        description="Does the lecture cover the requested focus / core concepts of the node?",
    )
    """ RU: раскрыты ли запрошенные понятия. """
    technical_correctness: Label3 = Field(
        description="Is the lecture technically correct by general domain knowledge?",
    )
    """ RU: техническая корректность. """


class TutorTurnJudgement(BaseModel):
    """Оценка одного хода тьютора в диалоге."""

    rationale: str = Field(
        description="2-4 sentences in Russian: key evidence for the verdicts."
    )
    """ RU: обоснование судьи. """
    responsiveness: Label3 = Field(
        description="Does the tutor address what the learner actually wrote?",
    )
    """ RU: отвечает ли тьютор на реплику ученика. """
    technical_correctness: Label3 = Field(
        description="Is the explanation technically correct?",
    )
    """ RU: техническая корректность объяснения. """
    grounding: Label3 = Field(
        description=(
            "Is the explanation consistent with FACT MANIFEST / RAG HINT "
            "(no contradictions, no invented specifics)?"
        ),
    )
    """ RU: согласованность с фактами контекста. """
    question_quality: Literal["yes", "partial", "no", "no_question"] = Field(
        description=(
            "Is the follow-up a single clear question on the node topic that advances "
            "the learner (not a repeat, not multiple questions)?"
        ),
    )
    """ RU: качество следующего вопроса. """


class GradingJudgement(BaseModel):
    """Проверка вердикта оценщика ответа ученика (sub_concept_gap)."""

    rationale: str = Field(
        description="2-4 sentences in Russian: your own reading of the answer."
    )
    """ RU: собственная оценка ответа судьёй — до сравнения с вердиктом. """
    own_grade: Literal["correct", "partial", "incorrect", "off_topic"] = Field(
        description="Your independent grade of the learner's answer to the tutor's question.",
    )
    """ RU: независимая оценка ответа ученика. """
    agreement: Literal["agree", "partial", "disagree"] = Field(
        description="Does the EVALUATOR VERDICT match your grade (accuracy_grade and layer flags)?",
    )
    """ RU: согласие с вердиктом тьютора. """
    feedback_usefulness: Label3 = Field(
        description="Is the evaluator's focus_hint/evidence specific and actionable for the learner?",
    )
    """ RU: полезность обратной связи. """


class ChunkVerdict(BaseModel):
    chunk_id: str = Field(description="Exact id from the CHUNKS list, e.g. 'C3'.")
    """ RU: id чанка из списка. """
    relevance: Literal["relevant", "partial", "irrelevant"] = Field(
        description="'relevant' = directly helps answer the query; 'partial' = related background.",
    )
    """ RU: релевантность чанка запросу. """


class RetrievalJudgement(BaseModel):
    verdicts: list[ChunkVerdict] = Field(
        min_length=1, description="One verdict per chunk in CHUNKS, same ids."
    )
    """ RU: вердикт по каждому чанку. """


_COMMON_RULES = (
    "You are a strict evaluator of an AI tutoring system for software engineers. "
    "Judge only from the provided inputs plus general domain knowledge. "
    "Be conservative: when evidence is mixed, choose 'partial'. "
    "Write the rationale in Russian. Return JSON matching the schema."
)
SYSTEM_PROMPTS = {
    "dense_material": _COMMON_RULES
    + " Input: NODE TOPIC, NODE CONTEXT with evaluator directives, RAG MATERIAL given to the"
    " generator, and the generated LECTURE. A lecture that narrows to the directive's"
    " sub-concept or layer is on-topic. Evaluate the material quality and how faithfully"
    " the lecture uses it.",
    "tutor": _COMMON_RULES
    + " Input: NODE TOPIC, FACT MANIFEST and RAG HINT available to the tutor, the LEARNER"
    " MESSAGE and the TUTOR RESPONSE. Evaluate the tutor turn.",
    "sub_concept_gap": _COMMON_RULES
    + " Input: NODE TOPIC, the TUTOR QUESTION, the LEARNER ANSWER, the EVALUATION TARGET and"
    " the EVALUATOR VERDICT. First grade the answer yourself, then compare with the verdict.",
    "retrieval": _COMMON_RULES
    + " Input: a learner QUERY and numbered CHUNKS retrieved by a RAG system. Rate each chunk's"
    " relevance to the query. Return exactly one verdict per chunk id.",
}
SCHEMAS: dict[str, type[BaseModel]] = {
    "dense_material": LectureJudgement,
    "tutor": TutorTurnJudgement,
    "sub_concept_gap": GradingJudgement,
    "retrieval": RetrievalJudgement,
}


# --------------------------------------------------------------------------- payloads


def build_payload(ex: Exchange) -> str:
    s = ex.sections
    if ex.kind == "dense_material":
        meta = _node_meta(ex)
        body = ex.output.get("lecture_body") or json.dumps(
            ex.output, ensure_ascii=False
        )
        return (
            f"### NODE TOPIC\n{meta.get('title', '')}\n"
            f"Core concepts: {', '.join(meta.get('concepts', []))}\n"
            f"Requested focus: {_strip_subconcept_tag(s.get('user_query', ''))}\n\n"
            # Директивы оценщика (слой WHY/HOW, порог) задают законный фокус лекции.
            f"### NODE CONTEXT (directives)\n{_clip(s.get('node_metadata', ''), 3500)}\n\n"
            f"### RAG MATERIAL\n{_clip(ex.material, 12000) or '(empty)'}\n\n"
            f"### LECTURE\n{_clip(str(body), 9000)}"
        )
    if ex.kind == "tutor":
        out = ex.output
        response = "\n\n".join(
            str(out.get(k) or "")
            for k in ("technical_explanation", "follow_up_question")
            if out.get(k)
        )
        return (
            f"### NODE TOPIC\n{s.get('title', '')}\n"
            f"Core concepts: {_clip(s.get('core_concepts_list', ''), 1500)}\n\n"
            f"### FACT MANIFEST\n{_clip(s.get('fact_manifest', ''), 6000)}\n\n"
            f"### RAG HINT\n{_clip(s.get('rag_profile_hint', ''), 2000)}\n\n"
            f"### LEARNER MESSAGE\n{_clip(s.get('current_user_message', ''), 3000)}\n\n"
            f"### TUTOR RESPONSE\n{_clip(response, 6000)}\n"
            f"(follow_up_question field: {_clip(str(out.get('follow_up_question') or ''), 800) or 'none'})"
        )
    return (
        f"### NODE TOPIC\n{s.get('node_title', '')}\nGoal: {_clip(s.get('node_goal', ''), 1200)}\n\n"
        f"### TUTOR QUESTION\n{_clip(s.get('last_tutor_question', ''), 2000)}\n\n"
        f"### LEARNER ANSWER\n{_clip(s.get('user_message', ''), 3000)}\n\n"
        f"### EVALUATION TARGET\n{_clip(s.get('evaluation_target', '').split(chr(10))[0], 1500)}\n\n"
        f"### EVALUATOR VERDICT\n{_clip(json.dumps(ex.output, ensure_ascii=False), 3000)}"
    )


def deterministic_metrics(ex: Exchange) -> dict[str, Any]:
    if ex.kind == "dense_material":
        body = str(ex.output.get("lecture_body") or "")
        return {
            "material_chars": len(ex.material),
            "material_fallback": _FALLBACK_MARK in ex.material
            or not ex.material.strip(),
            "material_r_chunks": len(
                {n for t, n in _CITE_RE.findall(ex.material) if t == "R"}
            ),
            "lecture_cites": len(set(_CITE_RE.findall(body))),
            "lecture_chars": len(body),
        }
    if ex.kind == "tutor":
        return {"fact_manifest_chars": len(ex.sections.get("fact_manifest", ""))}
    return {}


# --------------------------------------------------------------------------- judge


_last_call = [0.0]


def call_judge(kind: str, payload: str) -> dict[str, Any]:
    from knowledge_engine.src.adapters.llm_providers.gemini_stateless import (
        run_gemini_structured_with_chain,
    )

    wait = JUDGE_MIN_INTERVAL_SEC - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()
    res = run_gemini_structured_with_chain(
        JUDGE_MODEL,
        SYSTEM_PROMPTS[kind],
        payload,
        "eval_judge",
        SCHEMAS[kind],
        f"eval_judge_{kind}",
        models=[JUDGE_MODEL],
        temperature=0.0,
    )
    return res.model_dump()


def _sample(exchanges: list[Exchange], per_cell: int, seed: int) -> list[Exchange]:
    cells: dict[tuple[str, str], list[Exchange]] = defaultdict(list)
    for ex in exchanges:
        if not ex.skip_reason:
            cells[(ex.kind, ex.epoch)].append(ex)
    rng = random.Random(seed)
    picked: list[Exchange] = []
    for key in sorted(cells):
        pool = sorted(cells[key], key=lambda e: str(e.path))
        rng.shuffle(pool)
        picked.extend(pool[:per_cell])
    return picked


def cmd_judge(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "judgements.jsonl"
    exchanges = collect(tuple(args.kinds.split(",")) if args.kinds else KINDS)
    skipped = Counter(ex.skip_reason for ex in exchanges if ex.skip_reason)
    picked = _sample(exchanges, args.per_cell, args.seed)
    if args.epochs:
        # Дооценка одной эпохи: выборка остальных эпох не пересэмплируется.
        keep = set(args.epochs.split(","))
        picked = [e for e in picked if e.epoch in keep]
    grid = Counter((e.kind, e.epoch) for e in picked)
    print(f"judge={JUDGE_MODEL} parsed={len(exchanges)} skipped={dict(skipped)}")
    for kind in KINDS:
        print(
            f"  {kind:16s} "
            + " ".join(f"{ep}={grid.get((kind, ep), 0)}" for ep, *_ in EPOCHS)
        )
    print(f"  total LLM calls planned: {len(picked)}")
    if args.dry_run:
        return 0
    done = set()
    if out_path.exists():
        done = {
            json.loads(line)["file"]
            for line in out_path.read_text().splitlines()
            if line
        }
    with out_path.open("a", encoding="utf-8") as fh:
        for i, ex in enumerate(picked, 1):
            rel = str(ex.path.relative_to(TRACES_DIR))
            if rel in done:
                continue
            row: dict[str, Any] = {
                "file": rel,
                "kind": ex.kind,
                "epoch": ex.epoch,
                "date": ex.date,
                "generator_model": ex.model,
                "judge_model": JUDGE_MODEL,
                **deterministic_metrics(ex),
            }
            try:
                row["judgement"] = call_judge(ex.kind, build_payload(ex))
            except Exception as exc:  # квота / контракт — фиксируем и идём дальше
                row["error"] = f"{type(exc).__name__}: {exc}"[:400]
                if "Quota" in type(exc).__name__:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print("quota exhausted — stop, rerun later to resume")
                    return 3
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"[{i}/{len(picked)}] {ex.kind} {ex.epoch} {rel} {'ERR' if 'error' in row else 'ok'}"
            )
    return cmd_summarize(args)


def _share(rows: list[dict[str, Any]], fld: str, good: tuple[str, ...]) -> str:
    vals = [r["judgement"].get(fld) for r in rows if r.get("judgement")]
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    return f"{100 * sum(v in good for v in vals) / len(vals):.0f}%"


_SUMMARY_FIELDS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "dense_material": [
        ("material_relevance", ("relevant",)),
        ("material_noise", ("no",)),
        ("groundedness", ("yes",)),
        ("citation_integrity", ("yes",)),
        ("concept_coverage", ("yes",)),
        ("technical_correctness", ("yes",)),
    ],
    "tutor": [
        ("responsiveness", ("yes",)),
        ("technical_correctness", ("yes",)),
        ("grounding", ("yes",)),
        ("question_quality", ("yes",)),
    ],
    "sub_concept_gap": [
        ("agreement", ("agree",)),
        ("feedback_usefulness", ("yes",)),
    ],
}


def cmd_summarize(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    rows = [
        json.loads(x)
        for x in (out_dir / "judgements.jsonl").read_text().splitlines()
        if x
    ]
    lines = ["# Качество тьютора по эпохам\n", "Эпохи:"]
    lines += [f"- **{n}** с {d}: {desc}" for n, d, desc in EPOCHS]
    for kind, fields in _SUMMARY_FIELDS.items():
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        extra = (
            ["empty/fallback материал", "медиана материала, симв."]
            if kind == "dense_material"
            else []
        )
        head = ["Эпоха", "N", "Ошибок судьи"] + [f for f, _ in fields] + extra
        lines += [
            "",
            f"## {kind} (доля лучшей оценки)",
            "",
            "| " + " | ".join(head) + " |",
            "|" + " --- |" * len(head),
        ]
        for ep, *_ in EPOCHS:
            er = [r for r in sub if r["epoch"] == ep]
            if not er:
                continue
            cells = [ep, str(len(er)), str(sum("error" in r for r in er))]
            cells += [_share(er, f, good) for f, good in fields]
            if kind == "dense_material":
                cells.append(
                    f"{100 * sum(r['material_fallback'] for r in er) / len(er):.0f}%"
                )
                cells.append(
                    str(int(statistics.median(r["material_chars"] for r in er)))
                )
            lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


# --------------------------------------------------------------------------- trace stats


def _pctl(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def cmd_trace_stats(args: argparse.Namespace) -> int:
    """Эксплуатационные параметры LLM-вызовов по эпохам — из заголовков трейсов, без LLM."""
    rows: list[dict[str, Any]] = []
    for p in sorted(TRACES_DIR.glob("*/turn_*_exchange.md")):
        m = _KIND_RE.match(p.name)
        if not m:
            continue
        kind = m.group(2)
        text = p.read_text(encoding="utf-8", errors="ignore")
        if _JUDGE_LABEL_RE.search(text) or kind.startswith(("live_e2e", "eval_judge")):
            continue
        if re.search(r":cur-1:n\d", text):
            continue
        ts = _TS_RE.search(text)
        if not ts:
            continue
        models = _MODEL_RE.findall(text)
        finish = _FINISH_RE.search(text)

        def num(rx: re.Pattern[str], text: str = text) -> int | None:
            x = rx.search(text)
            return int(x.group(1)) if x else None

        rows.append(
            {
                "session": p.parent.name,
                "turn": int(m.group(1)),
                "kind": kind,
                "epoch": _epoch_for(ts.group(1)) or "E0",
                "in_tokens": num(_IN_TOK_RE),
                "out_tokens": num(_OUT_TOK_RE),
                "sys_len": num(_SYS_LEN_RE),
                "payload_len": num(_PAYLOAD_LEN_RE),
                "finish": finish.group(1) if finish else "",
                "model": models[-1] if models else "",
                "json_ok": bool(_parse_output(text)),
            }
        )
    kinds = Counter(r["kind"] for r in rows)
    top = [k for k, n in kinds.most_common() if n >= args.min_calls]
    epochs = [e for e, *_ in EPOCHS] + (
        ["E0"] if any(r["epoch"] == "E0" for r in rows) else []
    )
    med = lambda v: _pctl([x for x in v if x is not None], 0.5)  # noqa: E731
    p95 = lambda v: _pctl([x for x in v if x is not None], 0.95)  # noqa: E731

    lines = [
        "# LLM-вызовы по эпохам (session_traces, без LLM)",
        "",
        "Токены — оценка из заголовка трейса. «Не STOP» — ответ обрезан или прерван.",
        "",
        "| Тип вызова | Эпоха | Вызовов | Вход, ток p50 / p95 | Выход, ток p50 | System, симв. p50 "
        "| Payload, симв. p50 | Не STOP | Не JSON | Модели |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in ["(все)"] + top:
        for ep in epochs:
            sub = [
                r
                for r in rows
                if r["epoch"] == ep and (kind == "(все)" or r["kind"] == kind)
            ]
            if not sub:
                continue
            models = Counter(r["model"] for r in sub)
            lines.append(
                f"| {kind} | {ep} | {len(sub)} | {med([r['in_tokens'] for r in sub])} / "
                f"{p95([r['in_tokens'] for r in sub])} | {med([r['out_tokens'] for r in sub])} "
                f"| {med([r['sys_len'] for r in sub])} | {med([r['payload_len'] for r in sub])} "
                f"| {100 * sum(r['finish'] not in ('FinishReason.STOP', 'STOP', '') for r in sub) / len(sub):.0f}% "
                f"| {100 * sum(not r['json_ok'] for r in sub) / len(sub):.0f}% "
                f"| {', '.join(f'{m.replace("gemini-", "")}:{n}' for m, n in models.most_common(3))} |"
            )

    text = "\n".join(lines) + "\n"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace_stats.md").write_text(text, encoding="utf-8")
    (out / "trace_stats.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(text)
    return 0


# --------------------------------------------------------------------------- retrieval replay


def cmd_export_queries(args: argparse.Namespace) -> int:
    """Входы исторических лекций → eval-set для eval_retrieval (без разметки)."""
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for ex in collect(("dense_material",)):
        if ex.skip_reason:
            continue
        meta = _node_meta(ex)
        title = meta.get("title", "")
        focus = _strip_subconcept_tag(ex.sections.get("user_query", ""))
        key = (title, focus)
        if not title or key in seen:
            continue
        seen.add(key)
        concepts = ", ".join(meta.get("concepts", [])[:8])
        question = ". ".join(x for x in (focus, title, concepts) if x)
        rows.append(
            {
                "id": f"L{len(rows) + 1:03d}",
                "question": question,
                "kind": "lecture",
                "epoch": ex.epoch,
                "source_trace": str(ex.path.relative_to(TRACES_DIR)),
            }
        )
    if args.include_tutor:
        # Реплики ученика + тема ноды: по ним в E4 работает dialog RAG.
        for ex in collect(("tutor",)):
            msg = " ".join(ex.sections.get("current_user_message", "").split())
            title = ex.sections.get("title", "").strip()
            if ex.skip_reason or len(msg) < 40 or (title, msg) in seen:
                continue
            seen.add((title, msg))
            rows.append(
                {
                    "id": f"D{len(rows) + 1:03d}",
                    "question": f"{title}. {msg[:600]}",
                    "kind": "dialog",
                    "epoch": ex.epoch,
                    "source_trace": str(ex.path.relative_to(TRACES_DIR)),
                }
            )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} queries → {args.out}")
    return 0


def cmd_judge_retrieval(args: argparse.Namespace) -> int:
    """Пулинг (как в TREC): чанки всех профилей по вопросу размечаются одним вызовом.

    Релевантные в пуле — псевдо-эталон: из него считаются Precision@k, Recall
    по пулу и корректность пустого ответа для каждого профиля бесплатно.
    """
    run_dir = Path(args.run_dir)
    questions = {
        q["id"]: q
        for q in (
            json.loads(x) for x in Path(args.eval_set).read_text().splitlines() if x
        )
    }
    by_q: dict[str, dict[str, list[str]]] = defaultdict(dict)
    texts: dict[str, dict[str, str]] = defaultdict(dict)
    for path in sorted(run_dir.glob("*.jsonl")):
        if path.name == "retrieval_judgements.jsonl":
            continue
        for line in path.read_text().splitlines():
            r = json.loads(line)
            by_q[r["id"]][r["profile"]] = r["selected"]
            texts[r["id"]].update(r.get("selected_texts") or {})
    out_path = run_dir / "retrieval_judgements.jsonl"
    done = {}
    if out_path.exists():
        done = {
            json.loads(x)["id"]: json.loads(x)
            for x in out_path.read_text().splitlines()
            if x
        }
    with out_path.open("a", encoding="utf-8") as fh:
        for qid in sorted(by_q):
            if qid in done or qid not in questions:
                continue
            keys = sorted(texts[qid])
            labels: dict[str, str] = {}
            if keys:
                ids = {f"C{i}": k for i, k in enumerate(keys, 1)}
                payload = (
                    f"### QUERY\n{questions[qid]['question']}\n\n### CHUNKS\n"
                    + "\n\n".join(
                        f"[{cid}]\n{_clip(texts[qid][k], 1800)}"
                        for cid, k in ids.items()
                    )
                )
                try:
                    res = call_judge("retrieval", payload)
                except Exception as exc:
                    print(f"{qid}: judge error {type(exc).__name__}: {exc}"[:300])
                    if "Quota" in type(exc).__name__:
                        return 3
                    continue
                labels = {
                    ids[v["chunk_id"]]: v["relevance"]
                    for v in res["verdicts"]
                    if v["chunk_id"] in ids
                }
            row = {"id": qid, "labels": labels, "n_pool": len(keys)}
            done[qid] = row
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"{qid}: pool={len(keys)} relevant={sum(v == 'relevant' for v in labels.values())}"
            )

    # Метрики по профилям из пула.
    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for qid, profiles in by_q.items():
        labels = done.get(qid, {}).get("labels")
        if labels is None:
            continue
        rel = {k for k, v in labels.items() if v == "relevant"}
        for prof, sel in profiles.items():
            st = stats[prof]
            if not rel:
                st["empty_when_nothing_relevant"].append(float(not sel))
                continue
            top = sel[: args.k]
            st["precision"].append(
                sum(k in rel for k in top) / len(top) if top else 0.0
            )
            st["pooled_recall"].append(len(rel & set(top)) / len(rel))
            st["noise_share"].append(
                sum(labels.get(k) == "irrelevant" for k in top) / len(top)
                if top
                else 0.0
            )
    head = "| Профиль | Precision@k | Recall по пулу | Доля шума | Пусто, когда релевантного нет (N) |"
    lines = [head, "| --- | --- | --- | --- | --- |"]
    for prof in sorted(stats):
        st = stats[prof]

        def f(k: str, st: dict = st) -> str:
            return f"{statistics.fmean(st[k]):.2f}" if st[k] else "—"

        lines.append(
            f"| {prof} | {f('precision')} | {f('pooled_recall')} | {f('noise_share')} "
            f"| {f('empty_when_nothing_relevant')} ({len(st['empty_when_nothing_relevant'])}) |"
        )
    table = "\n".join(lines) + "\n"
    (run_dir / "retrieval_judged_summary.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


# --------------------------------------------------------------------------- manual review


def cmd_export_review(args: argparse.Namespace) -> int:
    """Выборка оценённых обменов для ручной сверки: markdown для чтения + JSONL для оценок."""
    out_dir = Path(args.out_dir)
    rows = [
        json.loads(x)
        for x in (out_dir / "judgements.jsonl").read_text().splitlines()
        if x
    ]
    rows = [r for r in rows if r.get("judgement")]
    rng = random.Random(args.seed)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cells[(r["kind"], r["epoch"])].append(r)
    picked: list[dict[str, Any]] = []
    keys = sorted(cells)
    while len(picked) < args.n and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(picked) < args.n:
                pool = cells[k]
                picked.append(pool.pop(rng.randrange(len(pool))))
    md = [
        "# Ручная сверка LLM-судьи",
        "",
        "Для каждого пункта прочитайте вход и ответ, затем заполните в "
        "`review_labels.jsonl` поле `human` теми же значениями, что у судьи "
        "(yes/partial/no и т.п.). Вердикт судьи показан в конце пункта — "
        "лучше смотреть на него после своей оценки.",
        "",
    ]
    labels: list[str] = []
    for i, r in enumerate(picked, 1):
        ex = parse_exchange(TRACES_DIR / r["file"], r["kind"])
        fields = [f for f, _ in _SUMMARY_FIELDS[r["kind"]]]
        if r["kind"] == "sub_concept_gap":
            fields = ["own_grade", *fields]
        md += [
            f"## {i}. {r['kind']} · {r['epoch']} · `{r['file']}`",
            "",
            "```text",
            build_payload(ex) if ex else "(trace not found)",
            "```",
            "",
            "<details><summary>Вердикт судьи</summary>",
            "",
            "```json",
            json.dumps(r["judgement"], ensure_ascii=False, indent=2),
            "```",
            "</details>",
            "",
        ]
        labels.append(
            json.dumps(
                {
                    "n": i,
                    "file": r["file"],
                    "kind": r["kind"],
                    "fields": fields,
                    "human": {f: "" for f in fields},
                    "comment": "",
                },
                ensure_ascii=False,
            )
        )
    (out_dir / "review.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "review_labels.jsonl").write_text(
        "\n".join(labels) + "\n", encoding="utf-8"
    )
    print(f"{len(picked)} items → {out_dir / 'review.md'} + review_labels.jsonl")
    return 0


def cmd_review_agreement(args: argparse.Namespace) -> int:
    """Совпадение судьи с ручной оценкой: по полю и в целом (порог доверия 85%)."""
    out_dir = Path(args.out_dir)
    judged = {
        json.loads(x)["file"]: json.loads(x)
        for x in (out_dir / "judgements.jsonl").read_text().splitlines()
        if x
    }
    per_field: dict[str, list[int]] = defaultdict(list)
    for line in (out_dir / "review_labels.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        verdict = (judged.get(item["file"]) or {}).get("judgement") or {}
        for f, human in item["human"].items():
            if str(human).strip():
                per_field[f"{item['kind']}.{f}"].append(
                    int(str(human).strip() == str(verdict.get(f)))
                )
    total = [v for vals in per_field.values() for v in vals]
    if not total:
        print("в review_labels.jsonl нет заполненных полей human")
        return 1
    for f, vals in sorted(per_field.items()):
        print(f"{f}: {100 * sum(vals) / len(vals):.0f}% ({sum(vals)}/{len(vals)})")
    share = 100 * sum(total) / len(total)
    print(
        f"ИТОГО: {share:.0f}% ({sum(total)}/{len(total)}) — {'доверять' if share >= 85 else 'НЕ доверять'} (порог 85%)"
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--out-dir", required=True)
    j.add_argument(
        "--per-cell", type=int, default=12, help="max exchanges per kind×epoch"
    )
    j.add_argument("--seed", type=int, default=7)
    j.add_argument("--dry-run", action="store_true")
    j.add_argument(
        "--kinds", default="", help="comma list of kinds (default: all three)"
    )
    j.add_argument(
        "--epochs", default="", help="comma list of epochs to judge (default: all)"
    )
    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", required=True)
    e = sub.add_parser("export-queries")
    e.add_argument("--out", required=True)
    e.add_argument("--include-tutor", action="store_true", help="+ learner messages")
    er = sub.add_parser("export-review")
    er.add_argument("--out-dir", required=True)
    er.add_argument("--n", type=int, default=20)
    er.add_argument("--seed", type=int, default=11)
    ra = sub.add_parser("review-agreement")
    ra.add_argument("--out-dir", required=True)
    t = sub.add_parser("trace-stats")
    t.add_argument("--out-dir", required=True)
    t.add_argument(
        "--min-calls",
        type=int,
        default=40,
        help="kinds with fewer calls → only in (все)",
    )
    r = sub.add_parser("judge-retrieval")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--eval-set", required=True)
    r.add_argument("--k", type=int, default=4)
    args = p.parse_args()
    handlers = {
        "judge": cmd_judge,
        "summarize": cmd_summarize,
        "export-queries": cmd_export_queries,
        "judge-retrieval": cmd_judge_retrieval,
        "trace-stats": cmd_trace_stats,
        "export-review": cmd_export_review,
        "review-agreement": cmd_review_agreement,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
