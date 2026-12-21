r"""Перекрёстная проверка LLM-судьи Gemini независимой моделью Claude (вслепую).

Claude размечает весь пул пар «запрос — чанк» и те же обмены диалогов, что
судил ``gemini-3.1-flash-lite``; на каждый положительный вердикт релевантности
(и на каждую не лучшую оценку диалога) — дословная цитата. Промпт собирается
только из выгрузки и рубрики (``knowledge_engine/docs/eval/rubric_*.md``):
вердикты Gemini, профили, эпохи и даты лежат в отдельных ``*_key.jsonl``.
Поле ``human`` (ручной разбор) скрипт не заполняет и не меняет.

Порядок (из корня репо, ``PYTHONPATH=.``; нужен ``pip install anthropic`` и
``ant auth login`` или ``ANTHROPIC_API_KEY``):

  M=knowledge_engine.scripts.benchmarks.eval_crosscheck; E=knowledge_engine/.runs/eval; C=$E/crosscheck

  python -m $M export-pairs --run-dir $E/run1 --eval-set $E/lecture_queries.jsonl --out-dir $C
  python -m $M export-dialogs --dialog-dir $E/dialog --out-dir $C
  # Выборка по слоям вместо полной разметки (динамика по версиям / эпохам):
  python -m $M sample-strata --kind retrieval --out-dir $C --per-stratum 20
  python -m $M claude-judge --kind retrieval --out-dir $C --backend claude-code --ids-file $C/sample_retrieval_ids.txt
  python -m $M verify-quotes --kind retrieval --out-dir $C && python -m $M strata-summary --kind retrieval --out-dir $C
  python -m $M estimate --out-dir $C                         # объём и оценка стоимости, без API
  python -m $M claude-judge --kind retrieval --out-dir $C --limit 20   # пробный прогон
  python -m $M claude-judge --kind retrieval --out-dir $C --backend claude-code --workers 2  # по подписке
  python -m $M claude-judge --kind retrieval --out-dir $C --batch      # полный, Batch API (-50%)
  python -m $M claude-judge --kind dialog --out-dir $C --batch
  python -m $M verify-quotes --kind retrieval --out-dir $C
  python -m $M self-consistency --kind retrieval --out-dir $C --frac 0.1
  python -m $M compare-judges --kind retrieval --out-dir $C
  python -m $M recompute-metrics --kind retrieval --out-dir $C --run-dir $E/run1
  python -m $M sample-adjudication --out-dir $C        # потом: eval_review serve
  python -m $M score-adjudication --out-dir $C
  python -m $M export-pairs --audit-empty --run-dir $E/run1 --eval-set $E/lecture_queries.jsonl \
      --out-dir $C --scope top30                               # §6: запросы без релевантного в пуле
  python -m $M claude-judge --kind audit --out-dir $C --batch && python -m $M verify-quotes --kind audit --out-dir $C
  python -m $M audit-summary --out-dir $C
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field, ValidationError

from knowledge_engine.scripts.benchmarks.eval_dialog_quality import (
    _SUMMARY_FIELDS,
    TRACES_DIR,
    build_payload,
    parse_exchange,
    pooled_metrics,
)
from knowledge_engine.scripts.benchmarks.eval_review import (
    BASELINE_CHUNKS,
    _load_corpus,
    _load_labels,
    _load_questions,
    _load_run,
    _read_jsonl,
    _refuse_overwrite_labels,
    _write_jsonl,
    agreement_block,
    cosine_rank,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUBRIC_DIR = REPO_ROOT / "knowledge_engine" / "docs" / "eval"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
# Цены Claude Opus 5.5, $/1M токенов (вход / выход; Batch API — половина).
PRICE_IN, PRICE_OUT = 4.0, 20.0
GEMINI_TO_CLAUDE = {"relevant": "yes", "partial": "partial", "irrelevant": "no"}
CLAUDE_TO_GEMINI = {v: k for k, v in GEMINI_TO_CLAUDE.items()}
DIALOG_KINDS = ("dense_material", "tutor", "sub_concept_gap")
QUOTE_FREE_VALUES = {"empty", "no_citations", "no_question"}


# --------------------------------------------------------------------------- contracts


class RetrievalVerdict(BaseModel):
    """Вердикт Claude по паре «запрос — чанк»."""

    evidence_quote: str = Field(
        description="Verbatim quote from CHUNK TEXT (<= 30 words) for yes/partial; empty for no."
    )
    """ RU: дословная цитата из чанка (для yes/partial). """
    verdict: Literal["yes", "partial", "no"] = Field(
        description="Relevance per the rubric."
    )
    """ RU: вердикт по рубрике. """
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in the verdict."
    )
    """ RU: уверенность. """
    rationale: str = Field(description="One sentence in Russian.")
    """ RU: обоснование, одно предложение. """


class Evidence(BaseModel):
    field: str = Field(description="Name of the judged field this quote supports.")
    """ RU: поле, к которому относится цитата. """
    quote: str = Field(
        description="Verbatim quote from the exchange text, <= 30 words."
    )
    """ RU: дословная цитата из обмена. """


class LectureVerdict(BaseModel):
    rationale: str = Field(description="Two to four sentences in Russian.")
    material_relevance: Literal["relevant", "partial", "off_topic", "empty"]
    material_noise: Literal["yes", "partial", "no"]
    groundedness: Literal["yes", "partial", "no"]
    citation_integrity: Literal["yes", "partial", "no", "no_citations"]
    concept_coverage: Literal["yes", "partial", "no"]
    technical_correctness: Literal["yes", "partial", "no"]
    evidence: list[Evidence] = Field(
        description="One entry per field with a non-best value."
    )


class TutorVerdict(BaseModel):
    rationale: str = Field(description="Two to four sentences in Russian.")
    responsiveness: Literal["yes", "partial", "no"]
    technical_correctness: Literal["yes", "partial", "no"]
    grounding: Literal["yes", "partial", "no"]
    question_quality: Literal["yes", "partial", "no", "no_question"]
    evidence: list[Evidence] = Field(
        description="One entry per field with a non-best value."
    )


class GradingVerdict(BaseModel):
    rationale: str = Field(description="Two to four sentences in Russian.")
    own_grade: Literal["correct", "partial", "incorrect", "off_topic"]
    agreement: Literal["agree", "partial", "disagree"]
    feedback_usefulness: Literal["yes", "partial", "no"]
    evidence: list[Evidence] = Field(
        description="One entry per field with a non-best value."
    )


DIALOG_MODELS: dict[str, type[BaseModel]] = {
    "dense_material": LectureVerdict,
    "tutor": TutorVerdict,
    "sub_concept_gap": GradingVerdict,
}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema для structured outputs: все поля обязательны, лишние запрещены."""
    schema = model.model_json_schema()

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema


def _best(kind: str, field: str) -> tuple[str, ...]:
    return ("correct",) if field == "own_grade" else dict(_SUMMARY_FIELDS[kind])[field]


def dialog_fields(kind: str) -> list[str]:
    names = [f for f, _ in _SUMMARY_FIELDS[kind]]
    return ["own_grade", *names] if kind == "sub_concept_gap" else names


# --------------------------------------------------------------------------- export


def _hash(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


_API_TURN_RE = re.compile(
    r"^- \*\*Role: (USER|MODEL)\*\*\n```\n(.*?)\n```", re.M | re.S
)
_USER_MSG_RE = re.compile(r"^### current_user_message\n(.*)", re.M | re.S)


def _clip_turn(text: str, head: int = 900, tail: int = 500) -> str:
    """Один ход предыстории: начало и конец (вопрос тьютора обычно в конце)."""
    text = " ".join((text or "").split())
    return text if len(text) <= head + tail else f"{text[:head]} … {text[-tail:]}"


def api_history_turns(trace_text: str, n_exchanges: int = 2) -> str:
    """Последние обмены из «2. API TURNS» (нативная история Gemini): реплика ученика и
    объяснение + вопрос тьютора; служебные блоки промпта отбрасываются."""
    start = trace_text.find("## 2. API TURNS")
    end = trace_text.find("## 3. CURRENT", start)
    if start < 0:
        return ""
    lines = []
    for role, body in _API_TURN_RE.findall(
        trace_text[start : end if end > 0 else None]
    ):
        if role == "USER":
            m = _USER_MSG_RE.search(body)
            if m:
                lines.append(f"Learner: {_clip_turn(m.group(1))}")
            continue
        try:
            out = json.loads(body)
        except json.JSONDecodeError:
            continue
        text = " ".join(
            str(out.get(f) or "")
            for f in ("tutor_message", "technical_explanation", "follow_up_question")
        ).strip()
        if text:
            lines.append(f"Tutor: {_clip_turn(text)}")
    return "\n\n".join(lines[-2 * n_exchanges :])


_SLIDING_RE = re.compile(r"^(user|tutor): ", re.M)


def sliding_window_turns(window: str, n_exchanges: int = 2) -> str:
    """Последние обмены из раздела sliding_window_last_N («user: …» / «tutor: …»)."""
    marks = list(_SLIDING_RE.finditer(window or ""))
    turns = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(window)
        who = "Learner" if m.group(1) == "user" else "Tutor"
        turns.append(f"{who}: {_clip_turn(window[m.end() : end])}")
    return "\n\n".join(turns[-2 * n_exchanges :])


def _previous_turns(source_trace: str) -> str:
    """Два последних обмена до реплики: «2. API TURNS», иначе самый поздний
    sliding_window_last_N (на первом ходу сессии там лежат лекции и прежние ходы)."""
    if not source_trace:
        return ""
    path = TRACES_DIR / source_trace
    if not path.exists():
        return ""
    turns = api_history_turns(path.read_text(encoding="utf-8", errors="ignore"))
    if not turns:
        ex = parse_exchange(path, "tutor")
        windows = [
            v
            for k, v in (ex.sections.items() if ex else [])
            if k.startswith("sliding_window_last_")
        ]
        turns = sliding_window_turns(windows[-1]) if windows else ""
    return turns


def build_pairs(
    questions: dict[str, dict[str, Any]],
    pool: dict[str, list[str]],
    corpus: dict[str, dict[str, Any]],
    previous: Callable[[str], str],
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Пары для разметки (без вердиктов и профилей) + ключи, которых нет в корпусе."""
    items, missing = [], []
    for qid in sorted(pool):
        q = questions[qid]
        for key in sorted(pool[qid]):
            chunk = corpus.get(key)
            if chunk is None:
                missing.append(key)
                continue
            items.append(
                {
                    "pair_id": _hash(qid, key),
                    "qtype": "lecture" if q.get("kind") == "lecture" else "dialog",
                    "query": q["question"],
                    "previous_turns": (
                        previous(q.get("source_trace", ""))
                        if q.get("kind") != "lecture"
                        else ""
                    ),
                    "title": chunk["title"],
                    "window_summary": chunk.get("window_summary", ""),
                    "chunk_text": chunk["text"],
                }
            )
    random.Random(seed).shuffle(items)
    return items, missing


def cmd_export_pairs(args: argparse.Namespace) -> int:
    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = _load_questions(Path(args.eval_set))
    labels = _load_labels(run_dir)
    selected, _ = _load_run(run_dir)
    corpus_rows = _load_corpus(args.cutoff)
    if len(corpus_rows) != BASELINE_CHUNKS:
        print(
            f"СТОП: в корпусе {len(corpus_rows)} чанков, ожидается {BASELINE_CHUNKS} (дамп замеров)"
        )
        return 1
    corpus = {c["key"]: c for c in corpus_rows}
    prefix = "audit" if args.audit_empty else "pairs"
    if args.audit_empty:
        # Реплики без relevant в пуле: весь корпус или топ-N векторного поиска.
        from knowledge_engine.src.shared.ml_runtime.bge_m3_embed import (
            embed_texts_bge_m3,
        )

        empty = sorted(
            qid
            for qid, lab in labels.items()
            if lab
            and "relevant" not in lab.values()
            and questions[qid].get("kind") != "lecture"
        )
        keys = [c["key"] for c in corpus_rows]
        pool = {}
        for qid in empty:
            if args.scope == "all":
                pool[qid] = keys
            else:
                vec = embed_texts_bge_m3([questions[qid]["question"]])[0]
                top = cosine_rank(
                    vec, [c["vector"] for c in corpus_rows], int(args.scope[3:])
                )
                pool[qid] = [keys[i] for i, _ in top]
    else:
        pool = {qid: list(lab) for qid, lab in labels.items() if lab}
    items, missing = build_pairs(questions, pool, corpus, _previous_turns, args.seed)
    key_rows = []
    for qid, keys in pool.items():
        for key in keys:
            if key in corpus:
                profiles = sorted(
                    p
                    for p, sel in selected.get(qid, {}).items()
                    if key in sel[: args.k]
                )
                key_rows.append(
                    {
                        "pair_id": _hash(qid, key),
                        "qid": qid,
                        "chunk": key,
                        "gemini": labels.get(qid, {}).get(key),
                        "profiles": profiles,
                    }
                )
    _write_jsonl(out_dir / f"{prefix}.jsonl", items)
    _write_jsonl(out_dir / f"{prefix}_key.jsonl", key_rows)
    by_type = Counter(i["qtype"] for i in items)
    with_ctx = sum(bool(i["previous_turns"]) for i in items)
    print(
        f"{len(items)} пар → {out_dir / (prefix + '.jsonl')}; по типам {dict(by_type)}; "
        f"с предыдущими ходами {with_ctx}; нет в корпусе {len(missing)}"
    )
    return 0


def cmd_export_dialogs(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for r in _read_jsonl(Path(args.dialog_dir) / "judgements.jsonl")
        if r.get("judgement")
    ]
    items, keys = [], []
    for r in rows:
        ex = parse_exchange(TRACES_DIR / r["file"], r["kind"])
        if ex is None:
            continue
        payload = build_payload(ex)
        prev = _previous_turns(r["file"]) if r["kind"] == "tutor" else ""
        if prev:
            payload = f"### PREVIOUS TURNS (context only)\n{prev}\n\n{payload}"
        item_id = _hash(r["file"])
        items.append({"item_id": item_id, "kind": r["kind"], "payload": payload})
        keys.append(
            {
                "item_id": item_id,
                "file": r["file"],
                "kind": r["kind"],
                "epoch": r["epoch"],
                "gemini": {f: r["judgement"].get(f) for f in dialog_fields(r["kind"])},
                "material_fallback": r.get("material_fallback"),
            }
        )
    random.Random(args.seed).shuffle(items)
    _write_jsonl(out_dir / "dialogs.jsonl", items)
    _write_jsonl(out_dir / "dialogs_key.jsonl", keys)
    print(
        f"{len(items)} обменов → {out_dir / 'dialogs.jsonl'}; {dict(Counter(i['kind'] for i in items))}"
    )
    return 0


# --------------------------------------------------------------------------- claude judge


def _rubric(kind: str) -> str:
    name = (
        "rubric_retrieval.md" if kind in ("retrieval", "audit") else "rubric_dialog.md"
    )
    return (RUBRIC_DIR / name).read_text(encoding="utf-8")


def retrieval_prompt(item: dict[str, Any]) -> str:
    qtype = (
        "lecture input"
        if item["qtype"] == "lecture"
        else "learner message in a tutoring dialog"
    )
    parts = [f"### QUERY TYPE\n{qtype}"]
    if item.get("previous_turns"):
        parts.append(f"### PREVIOUS TURNS (context only)\n{item['previous_turns']}")
    parts += [
        f"### QUERY\n{item['query'].strip()}",
        f"### CHUNK TITLE (orientation only)\n{item['title']}",
        f"### WINDOW SUMMARY (orientation only)\n{item['window_summary'] or '(none)'}",
        f"### CHUNK TEXT\n{item['chunk_text']}",
    ]
    return "\n\n".join(parts)


def dialog_prompt(item: dict[str, Any]) -> str:
    return f"### KIND\n{item['kind']}\n\n{item['payload']}"


def _item_id(kind: str, item: dict[str, Any]) -> str:
    return item["pair_id"] if kind in ("retrieval", "audit") else item["item_id"]


def request_params(
    kind: str, item: dict[str, Any], model: str, effort: str
) -> dict[str, Any]:
    """Один запрос Messages API; без temperature (Opus 5.5 её не принимает) и без fallbacks:
    отказ модели записывается как исход, а не доразмечается другой моделью."""
    if kind in ("retrieval", "audit"):
        schema, text = strict_schema(RetrievalVerdict), retrieval_prompt(item)
    else:
        schema, text = strict_schema(DIALOG_MODELS[item["kind"]]), dialog_prompt(item)
    return {
        "model": model,
        "max_tokens": 16000,
        "system": _rubric(kind),
        "messages": [{"role": "user", "content": text}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": schema},
        },
    }


def parse_response(kind: str, item: dict[str, Any], message: Any) -> dict[str, Any]:
    """Ответ API → строка меток; отказ / обрыв / невалидный JSON — отдельный статус."""
    usage = getattr(message, "usage", None)
    row: dict[str, Any] = {
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", 0),
            "output_tokens": getattr(usage, "output_tokens", 0),
        }
    }
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        return {
            **row,
            "status": "refusal",
            "refusal_category": getattr(details, "category", None),
        }
    if message.stop_reason == "max_tokens":
        return {**row, "status": "max_tokens"}
    text = next((b.text for b in message.content if b.type == "text"), "")
    model = (
        RetrievalVerdict
        if kind in ("retrieval", "audit")
        else DIALOG_MODELS[item["kind"]]
    )
    try:
        parsed = model.model_validate_json(text)
    except ValidationError as exc:
        return {**row, "status": "invalid", "error": str(exc)[:300]}
    return {**row, "status": "ok", "label": parsed.model_dump()}


def _items_and_out(
    kind: str, out_dir: Path, out_name: str | None
) -> tuple[list[dict[str, Any]], Path]:
    src = {"retrieval": "pairs", "audit": "audit", "dialog": "dialogs"}[kind]
    items = _read_jsonl(out_dir / f"{src}.jsonl")
    return items, out_dir / (out_name or f"claude_{src}.jsonl")


def _manifest_entry(
    kind: str, model: str, effort: str, n: int, mode: str
) -> dict[str, Any]:
    rubric = _rubric(kind)
    return {
        "kind": kind,
        "model": model,
        "effort": effort,
        "mode": mode,
        "requests": n,
        "rubric_sha1": hashlib.sha1(rubric.encode()).hexdigest(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_sync(
    kind: str,
    items: list[dict[str, Any]],
    out_path: Path,
    client: Any,
    model: str,
    effort: str,
    workers: int,
) -> Counter:
    """Синхронные вызовы с докачкой по id; клиент подменяется в тестах."""

    def one(item: dict[str, Any]) -> dict[str, Any]:
        try:
            msg = client.messages.create(**request_params(kind, item, model, effort))
        except (
            Exception
        ) as exc:  # noqa: BLE001 — ошибка одного запроса не роняет прогон
            return {
                "id": _item_id(kind, item),
                "model": model,
                "status": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            }
        return {
            "id": _item_id(kind, item),
            "model": model,
            **parse_response(kind, item, msg),
        }

    stats: Counter = Counter()
    with (
        out_path.open("a", encoding="utf-8") as fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for row in pool.map(one, items):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            stats[row["status"]] += 1
    return stats


class ClaudeCodeClient:
    """Тот же запрос через неинтерактивный Claude Code (`claude -p`) — по подписке, без API-ключа.

    Рубрика идёт в --system-prompt (заменяет системный промпт Claude Code), схема — в
    --json-schema; инструменты, MCP, CLAUDE.md, настройки и сессии отключены, запуск из
    пустого временного каталога: модель видит только рубрику и выгруженную пару."""

    def __init__(self, timeout: float = 600.0, binary: str = "claude") -> None:
        self.binary = shutil.which(binary) or binary
        self.timeout = timeout
        self.messages = self
        self._cwd = tempfile.mkdtemp(prefix="ke_crosscheck_")

    def command(self, params: dict[str, Any]) -> list[str]:
        cfg = params["output_config"]
        return [
            self.binary,
            "-p",
            "--model", params["model"],
            "--effort", cfg["effort"],
            "--system-prompt", params["system"],
            "--json-schema", json.dumps(cfg["format"]["schema"], ensure_ascii=False),
            "--tools", "",
            "--output-format", "json",
            "--no-session-persistence",
            "--setting-sources", "",
            "--strict-mcp-config",
        ]  # fmt: skip

    def create(self, **params: Any) -> SimpleNamespace:
        proc = subprocess.run(
            self.command(params),
            input=params["messages"][0]["content"],
            capture_output=True,
            text=True,
            timeout=self.timeout,
            cwd=self._cwd,
        )
        return self.to_message(proc.stdout, params["model"], proc.stderr)

    @staticmethod
    def to_message(stdout: str, model: str, stderr: str = "") -> SimpleNamespace:
        """JSON-итог `claude -p` → объект с полями ответа Messages API (для parse_response)."""
        try:
            out = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"claude -p: не JSON: {(stdout or stderr)[:300]}"
            ) from exc
        if out.get("is_error") or out.get("subtype") != "success":
            raise RuntimeError(
                f"claude -p: {out.get('subtype')} {out.get('api_error_status')} {str(out.get('result'))[:200]}"
            )
        used = out.get("modelUsage", {}).get(model, {})
        structured = out.get("structured_output")
        text = (
            json.dumps(structured, ensure_ascii=False)
            if structured is not None
            else out.get("result", "")
        )
        stop = "refusal" if out.get("stop_reason") == "refusal" else "end_turn"
        return SimpleNamespace(
            stop_reason=stop,
            stop_details=None,
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(
                input_tokens=used.get("inputTokens", 0)
                + used.get("cacheReadInputTokens", 0)
                + used.get("cacheCreationInputTokens", 0),
                output_tokens=used.get("outputTokens", 0),
            ),
        )


def run_batch(
    kind: str,
    items: list[dict[str, Any]],
    out_path: Path,
    client: Any,
    model: str,
    effort: str,
    poll: float,
) -> Counter:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    by_id = {_item_id(kind, i): i for i in items}
    batch = client.messages.batches.create(
        requests=[
            Request(
                custom_id=cid,
                params=MessageCreateParamsNonStreaming(
                    **request_params(kind, it, model, effort)
                ),
            )
            for cid, it in by_id.items()
        ]
    )
    (out_path.parent / f"batch_{kind}.id").write_text(batch.id)
    print(f"batch {batch.id}: {len(by_id)} запросов; жду…")
    while (
        batch := client.messages.batches.retrieve(batch.id)
    ).processing_status != "ended":
        time.sleep(poll)
    stats: Counter = Counter()
    with out_path.open("a", encoding="utf-8") as fh:
        for res in client.messages.batches.results(batch.id):
            item = by_id[res.custom_id]
            if res.result.type == "succeeded":
                row = {
                    "id": res.custom_id,
                    "model": model,
                    **parse_response(kind, item, res.result.message),
                }
            else:
                row = {
                    "id": res.custom_id,
                    "model": model,
                    "status": f"batch_{res.result.type}",
                }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[row["status"]] += 1
    return stats


def cmd_claude_judge(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    items, out_path = _items_and_out(args.kind, out_dir, args.out_name)
    done = (
        {r["id"] for r in _read_jsonl(out_path) if r.get("status") == "ok"}
        if out_path.exists()
        else set()
    )
    if args.ids_file:
        wanted = set(Path(args.ids_file).read_text().split())
        items = [i for i in items if _item_id(args.kind, i) in wanted]
    todo = [i for i in items if args.redo or _item_id(args.kind, i) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(
        f"{args.kind}: всего {len(items)}, готово {len(done)}, к разметке {len(todo)} ({args.model}, effort={args.effort})"
    )
    if not todo:
        return 0
    if args.backend == "claude-code":
        if args.batch:
            print("--batch только для --backend api")
            return 1
        client: Any = ClaudeCodeClient()
        mode = "claude-code"
    else:
        import anthropic

        client = anthropic.Anthropic()
        mode = "batch" if args.batch else "sync"
    with (out_dir / "manifest_runs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                _manifest_entry(args.kind, args.model, args.effort, len(todo), mode)
            )
            + "\n"
        )
    if args.batch:
        stats = run_batch(
            args.kind, todo, out_path, client, args.model, args.effort, args.poll
        )
    else:
        stats = run_sync(
            args.kind, todo, out_path, client, args.model, args.effort, args.workers
        )
    print(f"итог: {dict(stats)} → {out_path}")
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    """Объём запросов и грубая оценка стоимости (символы / 3 ≈ токены)."""
    out_dir = Path(args.out_dir)
    total = 0.0
    for kind in ("retrieval", "dialog", "audit"):
        src = {"retrieval": "pairs", "audit": "audit", "dialog": "dialogs"}[kind]
        path = out_dir / f"{src}.jsonl"
        if not path.exists():
            continue
        items = _read_jsonl(path)
        rubric = len(_rubric(kind))
        prompt = retrieval_prompt if kind != "dialog" else dialog_prompt
        tin = sum((rubric + len(prompt(i))) / 3 for i in items)
        tout = len(items) * args.out_tokens
        cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
        total += cost
        print(
            f"{kind:9s} {len(items):4d} запросов, вход ~{tin / 1e6:.2f}M ток, выход ~{tout / 1e6:.2f}M — ~${cost:.0f} (Batch ~${cost / 2:.0f})"
        )
    print(
        f"ИТОГО ~${total:.0f} (Batch ~${total / 2:.0f}); +10% на self-consistency. Выход — допущение {args.out_tokens} ток/запрос с учётом thinking."
    )
    return 0


# --------------------------------------------------------------------------- quotes


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[«»“”„\"'`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_found(quote: str, source: str) -> bool:
    """Цитата есть в тексте с точностью до пробелов, регистра и кавычек; «…» делит на части."""
    parts = [p for p in re.split(r"\.\.\.|…", _norm(quote)) if p.strip()]
    src = _norm(source)
    return bool(parts) and all(p.strip() in src for p in parts)


def _latest(path: Path) -> dict[str, dict[str, Any]]:
    """Последняя успешная строка на id (докачка пишет дописыванием)."""
    out: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(path):
        if r.get("status") == "ok" or r["id"] not in out:
            out[r["id"]] = r
    return out


def verify_retrieval(item: dict[str, Any], label: dict[str, Any]) -> tuple[str, str]:
    """→ (итоговый вердикт, флаг). yes/partial без найденной цитаты → no."""
    verdict, quote = label["verdict"], label.get("evidence_quote", "")
    if verdict == "no":
        return "no", ""
    if not quote.strip():
        return "no", "no_quote"
    if not quote_found(quote, item["chunk_text"]):
        return "no", "quote_not_found"
    return verdict, ""


def verify_dialog(item: dict[str, Any], label: dict[str, Any]) -> list[str]:
    """Поля с не лучшей оценкой, для которых нет найденной цитаты (вердикт не меняется)."""
    quotes = {e["field"]: e["quote"] for e in label.get("evidence", [])}
    bad = []
    for f in dialog_fields(item["kind"]):
        value = label.get(f)
        if value in _best(item["kind"], f) or value in QUOTE_FREE_VALUES:
            continue
        if not quote_found(quotes.get(f, ""), item["payload"]):
            bad.append(f)
    return bad


def cmd_verify_quotes(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    items, out_path = _items_and_out(args.kind, out_dir, args.out_name)
    by_id = {_item_id(args.kind, i): i for i in items}
    rows = _latest(out_path)
    flags: Counter = Counter()
    verified = []
    for rid, r in rows.items():
        if r.get("status") != "ok":
            flags[r.get("status", "?")] += 1
            continue
        if args.kind in ("retrieval", "audit"):
            final, flag = verify_retrieval(by_id[rid], r["label"])
            flags[flag or "ok"] += 1
            verified.append(
                {
                    "id": rid,
                    "claude_raw": r["label"]["verdict"],
                    "claude": final,
                    "flag": flag,
                }
            )
        else:
            bad = verify_dialog(by_id[rid], r["label"])
            flags["missing_quote" if bad else "ok"] += 1
            verified.append(
                {"id": rid, "label": r["label"], "fields_without_quote": bad}
            )
    _write_jsonl(out_path.with_name(out_path.stem + "_verified.jsonl"), verified)
    n_pos = sum(1 for v in verified if v.get("claude_raw") in ("yes", "partial"))
    print(f"{len(verified)} меток; флаги: {dict(flags)}")
    if args.kind != "dialog" and n_pos:
        lost = flags["no_quote"] + flags["quote_not_found"]
        print(
            f"цитата не найдена у {lost} из {n_pos} положительных вердиктов ({100 * lost / n_pos:.1f}%) → засчитаны как no"
        )
    return 0


# --------------------------------------------------------------------------- comparison


def _verified(
    out_dir: Path, kind: str, name: str | None = None
) -> dict[str, dict[str, Any]]:
    src = {"retrieval": "pairs", "audit": "audit", "dialog": "dialogs"}[kind]
    path = out_dir / ((name or f"claude_{src}") + "_verified.jsonl")
    return {r["id"]: r for r in _read_jsonl(path)}


def binary_yes(xs: Sequence[str]) -> list[str]:
    """Как в Precision@4: в зачёт идёт только yes (relevant)."""
    return ["yes" if x == "yes" else "not" for x in xs]


def compare_retrieval(
    key: list[dict[str, Any]], claude: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    rows = [
        (k, claude[k["pair_id"]]["claude"])
        for k in key
        if k["pair_id"] in claude and k["gemini"]
    ]
    gem = [GEMINI_TO_CLAUDE[k["gemini"]] for k, _ in rows]
    cla = [c for _, c in rows]
    per_profile = {}
    for prof in sorted({p for k, _ in rows for p in k["profiles"]}):
        idx = [i for i, (k, _) in enumerate(rows) if prof in k["profiles"]]
        per_profile[prof] = agreement_block(
            binary_yes([gem[i] for i in idx]), binary_yes([cla[i] for i in idx])
        )
    return {
        "three_class": agreement_block(gem, cla),
        "binary_yes": agreement_block(binary_yes(gem), binary_yes(cla)),
        "per_profile_binary": per_profile,
        "gemini_yes_share": sum(g == "yes" for g in gem) / len(gem) if gem else None,
        "claude_yes_share": sum(c == "yes" for c in cla) / len(cla) if cla else None,
    }


def compare_dialog(
    key: list[dict[str, Any]], claude: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    exact: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    best: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for k in key:
        c = claude.get(k["item_id"])
        if not c:
            continue
        for f in dialog_fields(k["kind"]):
            g, v = str(k["gemini"].get(f)), str(c["label"].get(f))
            name = f"{k['kind']}.{f}"
            exact[name][0].append(g)
            exact[name][1].append(v)
            good = _best(k["kind"], f)
            best[name][0].append("best" if g in good else "other")
            best[name][1].append("best" if v in good else "other")
    return {
        "per_field_exact": {f: agreement_block(*v) for f, v in sorted(exact.items())},
        "per_field_best": {f: agreement_block(*v) for f, v in sorted(best.items())},
    }


def e5_grading_cases(
    key: list[dict[str, Any]], claude: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Обмены оценки ответа в E5, где Gemini поставил incorrect: какую оценку даёт Claude."""
    out = []
    for k in key:
        c = claude.get(k["item_id"])
        if k["kind"] != "sub_concept_gap" or k["epoch"] != "E5" or not c:
            continue
        if k["gemini"].get("own_grade") == "incorrect":
            out.append(
                {
                    "file": k["file"],
                    "gemini": "incorrect",
                    "claude": c["label"].get("own_grade"),
                    "claude_agreement": c["label"].get("agreement"),
                }
            )
    return sorted(out, key=lambda x: x["file"])


def audit_summary(
    key: list[dict[str, Any]], verified: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """По каждой реплике: absent — Claude не нашёл ни одного yes в корпусе;
    missed — yes есть у чанков, которых не было в пуле профилей (кандидаты на ручную проверку).
    """
    out: dict[str, dict[str, Any]] = {}
    for k in key:
        q = out.setdefault(
            k["qid"], {"judged": 0, "yes_in_pool": [], "yes_outside_pool": []}
        )
        v = verified.get(k["pair_id"])
        if v is None:
            continue
        q["judged"] += 1
        if v["claude"] == "yes":
            q["yes_in_pool" if k["gemini"] else "yes_outside_pool"].append(k["chunk"])
    for q in out.values():
        q["verdict"] = (
            "missed"
            if q["yes_outside_pool"]
            else ("in_pool" if q["yes_in_pool"] else "absent")
        )
    return out


def cmd_audit_summary(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    res = audit_summary(
        _read_jsonl(out_dir / "audit_key.jsonl"), _verified(out_dir, "audit")
    )
    (out_dir / "audit_summary.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    tally = Counter(q["verdict"] for q in res.values())
    print(f"реплик {len(res)}: {dict(tally)}")
    for qid, q in sorted(res.items()):
        if q["verdict"] != "absent":
            print(
                f"  {qid} {q['verdict']}: вне пула {q['yes_outside_pool']} · в пуле {q['yes_in_pool']}"
            )
    return 0


def _fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _fmt_k(k: float | None) -> str:
    return "—" if k is None else f"{k:.2f}"


def cmd_compare(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    claude = _verified(out_dir, args.kind)
    if args.kind == "retrieval":
        res = compare_retrieval(_read_jsonl(out_dir / "pairs_key.jsonl"), claude)
        b, t = res["binary_yes"], res["three_class"]
        lines = [
            "# Claude против Gemini: релевантность",
            "",
            f"- yes / не yes (как в Precision@4): совпадение {_fmt_pct(b['agreement'])}, каппа {_fmt_k(b['kappa'])}, N={b['n']}",
            f"- три класса: совпадение {_fmt_pct(t['agreement'])}, каппа {_fmt_k(t['kappa'])}",
            f"- доля yes: Gemini {_fmt_pct(res['gemini_yes_share'])}, Claude {_fmt_pct(res['claude_yes_share'])}",
            "",
            "Матрица (строки — Gemini, столбцы — Claude): "
            + json.dumps(t["confusion"], ensure_ascii=False),
            "",
            "| Профиль | N | Совпадение | Каппа |",
            "| --- | --- | --- | --- |",
            *(
                f"| {p} | {x['n']} | {_fmt_pct(x['agreement'])} | {_fmt_k(x['kappa'])} |"
                for p, x in res["per_profile_binary"].items()
            ),
        ]
    else:
        res = compare_dialog(_read_jsonl(out_dir / "dialogs_key.jsonl"), claude)
        lines = [
            "# Claude против Gemini: диалоги",
            "",
            "| Поле | N | Точное совпадение | Каппа | «Лучшая оценка» совпадает | Каппа (лучшая) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for f, x in res["per_field_exact"].items():
            y = res["per_field_best"][f]
            lines.append(
                f"| {f} | {x['n']} | {_fmt_pct(x['agreement'])} | {_fmt_k(x['kappa'])} "
                f"| {_fmt_pct(y['agreement'])} | {_fmt_k(y['kappa'])} |"
            )
        res["e5_incorrect_cases"] = e5_cases = e5_grading_cases(
            _read_jsonl(out_dir / "dialogs_key.jsonl"), claude
        )
        lines += [
            "",
            "## E5: Gemini поставил `incorrect` ответу ученика",
            "",
            "| Файл | Gemini own_grade | Claude own_grade | Claude agreement |",
            "| --- | --- | --- | --- |",
            *(
                f"| {c['file']} | {c['gemini']} | {c['claude']} | {c['claude_agreement']} |"
                for c in e5_cases
            ),
        ]
    (out_dir / f"compare_{args.kind}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    (out_dir / f"compare_{args.kind}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- strata (динамика по версиям)

MILESTONE_PROFILES = ("v0_vector", "v1_ce", "v2_ca", "v4_prod")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% интервал Уилсона для доли k/n — на малых слоях честнее нормального."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sample_strata(
    key: list[dict[str, Any]],
    stratum_of: Callable[[dict[str, Any]], list[str]],
    id_field: str,
    per: int,
    seed: int,
) -> dict[str, list[str]]:
    """До per объектов на слой, случайно (seed); объект может попасть в несколько слоёв."""
    by: dict[str, list[str]] = defaultdict(list)
    for k in key:
        for st in stratum_of(k):
            by[st].append(k[id_field])
    rng = random.Random(seed)
    return {
        st: sorted(rng.sample(sorted(ids), min(per, len(ids))))
        for st, ids in sorted(by.items())
    }


def cmd_sample_strata(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.kind == "retrieval":
        profiles = tuple(args.profiles.split(","))
        key = _read_jsonl(out_dir / "pairs_key.jsonl")
        strata = sample_strata(
            key,
            lambda k: [p for p in k["profiles"] if p in profiles],
            "pair_id",
            args.per_stratum,
            args.seed,
        )
    else:
        key = _read_jsonl(out_dir / "dialogs_key.jsonl")
        strata = sample_strata(
            key,
            lambda k: [f"{k['kind']}.{k['epoch']}"],
            "item_id",
            args.per_stratum,
            args.seed,
        )
    ids = sorted({i for v in strata.values() for i in v})
    (out_dir / f"sample_{args.kind}_ids.txt").write_text("\n".join(ids))
    (out_dir / f"sample_{args.kind}_strata.json").write_text(
        json.dumps(strata, ensure_ascii=False, indent=2)
    )
    print(f"{len(ids)} уникальных объектов → {out_dir / f'sample_{args.kind}_ids.txt'}")
    for st, v in strata.items():
        print(f"  {st}: {len(v)}")
    return 0


def strata_retrieval(
    strata: dict[str, list[str]],
    key: list[dict[str, Any]],
    claude: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Доля relevant среди выбранных профилем чанков (оценка Precision@4 по выборке пар):
    Gemini и Claude на одних и тех же размеченных Claude парах."""
    gem = {k["pair_id"]: k["gemini"] for k in key}
    out = {}
    for st, ids in strata.items():
        done = [i for i in ids if i in claude]
        g = sum(gem[i] == "relevant" for i in done)
        c = sum(claude[i]["claude"] == "yes" for i in done)
        out[st] = {
            "n": len(done),
            "gemini": g,
            "claude": c,
            "claude_ci": wilson(c, len(done)),
            "gemini_ci": wilson(g, len(done)),
        }
    return out


def _fmt_share(k: int, n: int, ci: Sequence[float]) -> str:
    return "—" if not n else f"{100 * k / n:.0f}% [{100 * ci[0]:.0f}–{100 * ci[1]:.0f}]"


def cmd_strata_summary(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    strata = json.loads((out_dir / f"sample_{args.kind}_strata.json").read_text())
    claude = _verified(out_dir, args.kind)
    if args.kind == "retrieval":
        res = strata_retrieval(strata, _read_jsonl(out_dir / "pairs_key.jsonl"), claude)
        lines = [
            "| Профиль (версия) | N пар | relevant: Gemini | relevant: Claude [95% ДИ] |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| {st} | {r['n']} | {_fmt_share(r['gemini'], r['n'], r['gemini_ci'])} "
            f"| {_fmt_share(r['claude'], r['n'], r['claude_ci'])} |"
            for st, r in res.items()
        ]
    else:
        sampled = {i for ids in strata.values() for i in ids}
        res = recompute_dialog(
            _read_jsonl(out_dir / "dialogs_key.jsonl"),
            {i: v for i, v in claude.items() if i in sampled},
        )
        lines = [
            "| Поле · эпоха | N | yes: Gemini | yes: Claude [95% ДИ] | yes или partial: Gemini / Claude |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, r in res.items():
            k = round(r["claude"] * r["n"])
            lines.append(
                f"| {name} | {r['n']} | {_fmt_pct(r['gemini'])} "
                f"| {_fmt_share(k, r['n'], wilson(k, r['n']))} "
                f"| {_fmt_pct(r['gemini_ok'])} / {_fmt_pct(r['claude_ok'])} |"
            )
    (out_dir / f"strata_{args.kind}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    (out_dir / f"strata_{args.kind}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- recompute


def recompute_retrieval(
    selected: dict[str, dict[str, list[str]]],
    key: list[dict[str, Any]],
    claude: dict[str, dict[str, Any]],
    k: int,
) -> dict[str, dict[str, dict[str, float]]]:
    """Те же pooled_metrics по меткам Gemini и Claude (Claude yes→relevant, partial→partial, no→irrelevant)."""
    gem_labels: dict[str, dict[str, str]] = defaultdict(dict)
    cla_labels: dict[str, dict[str, str]] = defaultdict(dict)
    for r in key:
        c = claude.get(r["pair_id"])
        if c is None or r["gemini"] is None:
            continue  # пара без меток обоих судей в сравнение не идёт
        gem_labels[r["qid"]][r["chunk"]] = r["gemini"]
        cla_labels[r["qid"]][r["chunk"]] = CLAUDE_TO_GEMINI[c["claude"]]
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, labels in (("gemini", gem_labels), ("claude", cla_labels)):
        agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for qid, by_prof in selected.items():
            if qid not in labels:
                continue
            for prof, sel in by_prof.items():
                for m, v in pooled_metrics(sel, labels[qid], k).items():
                    if m != "answerable":
                        agg[prof][m].append(v)
        out[name] = {
            prof: {m: round(statistics.fmean(v), 3) for m, v in ms.items()}
            | {"n_answerable": len(ms.get("precision", []))}
            for prof, ms in agg.items()
        }
    return out


def recompute_dialog(
    key: list[dict[str, Any]], claude: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Доля лучшей оценки (и «лучшая или partial») по эпохам и полям — Gemini и Claude
    на одних и тех же обменах."""
    cells: dict[tuple[str, str, str], dict[str, list[int]]] = defaultdict(
        lambda: {"gemini": [], "claude": [], "gemini_ok": [], "claude_ok": []}
    )
    for k in key:
        c = claude.get(k["item_id"])
        if not c:
            continue
        for f in dialog_fields(k["kind"]):
            good = _best(k["kind"], f)
            cell = cells[(k["kind"], f, k["epoch"])]
            ok = (*good, "partial")
            cell["gemini"].append(int(k["gemini"].get(f) in good))
            cell["claude"].append(int(c["label"].get(f) in good))
            cell["gemini_ok"].append(int(k["gemini"].get(f) in ok))
            cell["claude_ok"].append(int(c["label"].get(f) in ok))
    return {
        f"{kind}.{f}.{ep}": {
            "n": len(v["gemini"]),
            "gemini": round(statistics.fmean(v["gemini"]), 3),
            "claude": round(statistics.fmean(v["claude"]), 3),
            "gemini_ok": round(statistics.fmean(v["gemini_ok"]), 3),
            "claude_ok": round(statistics.fmean(v["claude_ok"]), 3),
        }
        for (kind, f, ep), v in sorted(cells.items())
    }


def cmd_recompute(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    claude = _verified(out_dir, args.kind)
    if args.kind == "retrieval":
        selected, _ = _load_run(Path(args.run_dir))
        res = recompute_retrieval(
            selected, _read_jsonl(out_dir / "pairs_key.jsonl"), claude, args.k
        )
        lines = [
            "| Профиль | Precision@4 Gemini / Claude | Recall@4 (пул) Gemini / Claude | Шум Gemini / Claude | Пусто, когда релевантного нет | N отвечаемых |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for prof in sorted(res["claude"]):
            g, c = res["gemini"].get(prof, {}), res["claude"][prof]

            def pair(m: str, g: dict = g, c: dict = c) -> str:
                return f"{g.get(m, float('nan')):.2f} / {c.get(m, float('nan')):.2f}"

            lines.append(
                f"| {prof} | {pair('precision')} | {pair('pooled_recall')} | {pair('noise_share')} "
                f"| {pair('empty_when_nothing_relevant')} | {g.get('n_answerable')} / {c.get('n_answerable')} |"
            )
    else:
        res = recompute_dialog(_read_jsonl(out_dir / "dialogs_key.jsonl"), claude)
        lines = ["| Поле · эпоха | N | Gemini | Claude |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {k} | {v['n']} | {_fmt_pct(v['gemini'])} | {_fmt_pct(v['claude'])} |"
            for k, v in res.items()
        ]
    (out_dir / f"summary_claude_{args.kind}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    (out_dir / f"summary_claude_{args.kind}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# --------------------------------------------------------------------------- self-consistency


def cmd_self_consistency(args: argparse.Namespace) -> int:
    """Повторная разметка случайной доли (seed) в отдельный файл и совпадение с первой."""
    out_dir = Path(args.out_dir)
    items, out_path = _items_and_out(args.kind, out_dir, None)
    first = _latest(out_path)
    ids = sorted(i for i, r in first.items() if r.get("status") == "ok")
    sample = sorted(
        random.Random(args.seed).sample(ids, max(1, round(len(ids) * args.frac)))
    )
    ids_file = out_dir / f"self_consistency_{args.kind}_ids.txt"
    ids_file.write_text("\n".join(sample))
    repeat_name = out_path.stem + "_repeat"
    if not args.compare_only:
        judge_args = argparse.Namespace(
            kind=args.kind,
            out_dir=str(out_dir),
            out_name=repeat_name + ".jsonl",
            ids_file=str(ids_file),
            limit=0,
            redo=False,
            model=args.model,
            effort=args.effort,
            batch=False,
            backend=args.backend,
            workers=args.workers,
            poll=60,
        )
        cmd_claude_judge(judge_args)
    second = _latest(out_dir / (repeat_name + ".jsonl"))
    if args.kind == "dialog":
        a, b = [], []
        for i in sample:
            if second.get(i, {}).get("status") == "ok":
                for f, v in first[i]["label"].items():
                    if f not in ("rationale", "evidence"):
                        a.append(f"{f}={v}")
                        b.append(f"{f}={second[i]['label'].get(f)}")
    else:
        a = [
            first[i]["label"]["verdict"]
            for i in sample
            if second.get(i, {}).get("status") == "ok"
        ]
        b = [
            second[i]["label"]["verdict"]
            for i in sample
            if second.get(i, {}).get("status") == "ok"
        ]
    block = agreement_block(a, b) if a else None
    (out_dir / f"self_consistency_{args.kind}.json").write_text(
        json.dumps(block, ensure_ascii=False, indent=2)
    )
    if block:
        print(
            f"Claude сам с собой ({args.kind}): {_fmt_pct(block['agreement'])}, каппа {_fmt_k(block['kappa'])}, N={block['n']}"
        )
    return 0


# --------------------------------------------------------------------------- adjudication


ADJUDICATION_OPTIONS = ("A", "B", "neither", "ambiguous")


def sample_adjudication(
    key: list[dict[str, Any]],
    verified: dict[str, dict[str, Any]],
    n_disagree: int,
    n_agree: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Спорные (поровну в обе стороны, сначала те, что меняют relevant/не relevant) и
    согласные случаи. Сторонам показываются только вердикты: обоснований у судьи Gemini
    нет, и обоснование с одной стороны раскрыло бы модель. A/B — в случайном порядке."""
    rng = random.Random(seed)
    up, down, agree = [], [], []
    for k in key:
        v = verified.get(k["pair_id"])
        if v is None or k["gemini"] is None:
            continue
        g, c = GEMINI_TO_CLAUDE[k["gemini"]], v["claude"]
        if g == c:
            agree.append(k)
        elif c == "yes" or (c == "partial" and g == "no"):
            up.append(k)  # Claude мягче
        else:
            down.append(k)  # Claude строже
    for pool in (up, down, agree):
        pool.sort(key=lambda k: k["pair_id"])
        rng.shuffle(pool)
    for pool in (
        up,
        down,
    ):  # расхождения по relevant влияют на Precision@4 — их первыми
        pool.sort(
            key=lambda k: not (
                (k["gemini"] == "relevant")
                != (verified[k["pair_id"]]["claude"] == "yes")
            )
        )
    half = n_disagree // 2
    picked = up[:half] + down[: n_disagree - half]
    if len(picked) < n_disagree:  # одной стороны не хватило — добираем из другой
        rest = [k for k in up[half:] + down[n_disagree - half :] if k not in picked]
        picked += rest[: n_disagree - len(picked)]
    picked += agree[:n_agree]
    rng.shuffle(picked)
    out = []
    for k in picked:
        claude_v = verified[k["pair_id"]]["claude"]
        gemini_v = GEMINI_TO_CLAUDE[k["gemini"]]
        a_is_claude = rng.random() < 0.5
        out.append(
            {
                "pair_id": k["pair_id"],
                "A": {"verdict": claude_v if a_is_claude else gemini_v},
                "B": {"verdict": gemini_v if a_is_claude else claude_v},
                "a_is": "claude" if a_is_claude else "gemini",
            }
        )
    return out


def cmd_sample_adjudication(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    labels_path = out_dir / "adjudication_labels.jsonl"
    if _refuse_overwrite_labels(labels_path):
        return 1
    key = _read_jsonl(out_dir / "pairs_key.jsonl")
    pairs = {p["pair_id"]: p for p in _read_jsonl(out_dir / "pairs.jsonl")}
    verified = _verified(out_dir, "retrieval")
    picked = sample_adjudication(
        key, verified, args.n_disagree, args.n_agree, args.seed
    )
    md = [
        "# Разбор расхождений судей",
        "",
        "Два независимых судьи (две разные модели) решали, подходит ли фрагмент статьи, "
        "чтобы тьютор ответил на запрос ученика. Их вердикты показаны как **A** и **B**; "
        "какая модель где — скрыто, порядок случайный. Решите по тексту фрагмента, кто прав.",
        "",
        "- `yes` — во фрагменте есть то, что нужно для ответа на запрос (или его существенной части);",
        "- `partial` — фрагмент по теме и полезен как фон, но сам на запрос не отвечает;",
        "- `no` — не по теме или непонятен без остальной статьи.",
        "",
        "Реплика ученика часто — ответ на вопрос тьютора; тогда фрагмент полезен, если помогает "
        "проверить или продолжить этот ответ. Заголовок и краткое содержание — только для ориентира: "
        "решает сам текст фрагмента.",
        "",
    ]
    labels = []
    for n, item in enumerate(picked, 1):
        p = pairs[item["pair_id"]]
        qtype = (
            "вход лекции" if p["qtype"] == "lecture" else "реплика ученика в диалоге"
        )
        md += [
            f"## {n}. Пара `{item['pair_id']}`",
            "",
            f"**A: {item['A']['verdict']}**  ·  **B: {item['B']['verdict']}**",
            "",
            f"### Запрос ({qtype})",
            "",
            "````text",
            p["query"].strip(),
            "````",
            "",
        ]
        if p.get("previous_turns"):
            md += [
                "### Предыдущие ходы диалога (контекст)",
                "",
                "````text",
                p["previous_turns"],
                "````",
                "",
            ]
        md += [f"### Фрагмент: {p['title']}", ""]
        if p.get("window_summary"):
            md += [f"*Краткое содержание:* {' '.join(p['window_summary'].split())}", ""]
        md += ["````text", p["chunk_text"], "````", ""]
        labels.append({"n": n, "id": item["pair_id"], "human": "", "comment": ""})
    (out_dir / "adjudication.md").write_text("\n".join(md), encoding="utf-8")
    _write_jsonl(labels_path, labels)
    _write_jsonl(
        out_dir / "adjudication_key.jsonl",
        [{"n": i + 1, **x} for i, x in enumerate(picked)],
    )
    print(
        f"{len(picked)} случаев → {out_dir / 'adjudication.md'} (разметка: eval_review serve)"
    )
    return 0


def score_adjudication(
    labels: list[dict[str, Any]], key: list[dict[str, Any]]
) -> dict[str, Any]:
    """Итог после раскрытия ключа: на спорных — кто прав; на согласных — оба правы или оба нет."""
    by_n = {k["n"]: k for k in key}
    tally: Counter = Counter()
    for r in labels:
        k = by_n[r["n"]]
        h = str(r["human"]).strip()
        if k["A"]["verdict"] == k["B"]["verdict"]:
            tally[
                {
                    "A": "agreed_both_right",
                    "B": "agreed_both_right",
                    "neither": "agreed_both_wrong",
                }.get(h, "agreed_ambiguous")
            ] += 1
        elif h in ("A", "B"):
            tally[
                f"{k['a_is'] if h == 'A' else ('gemini' if k['a_is'] == 'claude' else 'claude')}_right"
            ] += 1
        else:
            tally[f"disagreed_{h}"] += 1
    return dict(sorted(tally.items()))


def cmd_score_adjudication(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    labels = _read_jsonl(out_dir / "adjudication_labels.jsonl")
    missing = [
        r["n"] for r in labels if str(r["human"]).strip() not in ADJUDICATION_OPTIONS
    ]
    if missing:
        print(
            f"поле human заполнено не везде (A / B / neither / ambiguous): пункты {missing} — считать не буду"
        )
        return 1
    res = score_adjudication(labels, _read_jsonl(out_dir / "adjudication_key.jsonl"))
    (out_dir / "adjudication_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2)
    )
    print(res)
    return 0


# --------------------------------------------------------------------------- cli


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-pairs")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--eval-set", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--k", type=int, default=4)
    e.add_argument("--cutoff", default="2026-12-19 08:50:00+00")
    e.add_argument(
        "--audit-empty", action="store_true", help="§6: реплики без relevant в пуле"
    )
    e.add_argument("--scope", default="top30", help="all | topN (для --audit-empty)")
    d = sub.add_parser("export-dialogs")
    d.add_argument("--dialog-dir", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("estimate")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--out-tokens", type=int, default=600)
    j = sub.add_parser("claude-judge")
    j.add_argument("--kind", choices=("retrieval", "dialog", "audit"), required=True)
    j.add_argument("--out-dir", required=True)
    j.add_argument("--out-name", default=None)
    j.add_argument("--ids-file", default="")
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--model", default=DEFAULT_MODEL)
    j.add_argument(
        "--effort",
        default=DEFAULT_EFFORT,
        choices=("low", "medium", "high", "xhigh", "max"),
    )
    j.add_argument(
        "--backend",
        choices=("api", "claude-code"),
        default="api",
        help="api — Anthropic API (ключ/ant auth); claude-code — `claude -p` по подписке",
    )
    j.add_argument(
        "--redo",
        action="store_true",
        help="переразметить и уже готовые (вместе с --ids-file); последняя ok-строка побеждает",
    )
    j.add_argument("--batch", action="store_true")
    j.add_argument("--workers", type=int, default=4)
    j.add_argument("--poll", type=float, default=60.0)
    v = sub.add_parser("verify-quotes")
    v.add_argument("--kind", choices=("retrieval", "dialog", "audit"), required=True)
    v.add_argument("--out-dir", required=True)
    v.add_argument("--out-name", default=None)
    c = sub.add_parser("compare-judges")
    c.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    c.add_argument("--out-dir", required=True)
    r = sub.add_parser("recompute-metrics")
    r.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--run-dir", default="knowledge_engine/.runs/eval/run1")
    r.add_argument("--k", type=int, default=4)
    sc = sub.add_parser("self-consistency")
    sc.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    sc.add_argument("--out-dir", required=True)
    sc.add_argument("--frac", type=float, default=0.1)
    sc.add_argument("--seed", type=int, default=7)
    sc.add_argument("--model", default=DEFAULT_MODEL)
    sc.add_argument("--effort", default=DEFAULT_EFFORT)
    sc.add_argument("--workers", type=int, default=4)
    sc.add_argument("--compare-only", action="store_true")
    sc.add_argument("--backend", choices=("api", "claude-code"), default="api")
    a = sub.add_parser("sample-adjudication")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--n-disagree", type=int, default=15)
    a.add_argument("--n-agree", type=int, default=5)
    a.add_argument("--seed", type=int, default=42)
    sa = sub.add_parser("score-adjudication")
    sa.add_argument("--out-dir", required=True)
    ss = sub.add_parser("sample-strata")
    ss.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    ss.add_argument("--out-dir", required=True)
    ss.add_argument("--per-stratum", type=int, default=20)
    ss.add_argument("--profiles", default=",".join(MILESTONE_PROFILES))
    ss.add_argument("--seed", type=int, default=42)
    st = sub.add_parser("strata-summary")
    st.add_argument("--kind", choices=("retrieval", "dialog"), required=True)
    st.add_argument("--out-dir", required=True)
    au = sub.add_parser("audit-summary")
    au.add_argument("--out-dir", required=True)
    args = p.parse_args()
    handlers = {
        "export-pairs": cmd_export_pairs,
        "export-dialogs": cmd_export_dialogs,
        "estimate": cmd_estimate,
        "claude-judge": cmd_claude_judge,
        "verify-quotes": cmd_verify_quotes,
        "compare-judges": cmd_compare,
        "recompute-metrics": cmd_recompute,
        "self-consistency": cmd_self_consistency,
        "sample-adjudication": cmd_sample_adjudication,
        "score-adjudication": cmd_score_adjudication,
        "audit-summary": cmd_audit_summary,
        "sample-strata": cmd_sample_strata,
        "strata-summary": cmd_strata_summary,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
