r"""Retrieval eval: lecture RAG по профилям версий пайплайна (без LLM, бесплатно).

Профиль = набор env-флагов поверх текущего кода; каждый профиль — отдельный
процесс (settings читаются при импорте, CE-fallback «залипает» на процесс).
Пул кандидатов — глобальный поиск по rag_chunks (scope=None, без привязки к
ноде и без pinned-чанков), отбор — продовые ``_apply_rerank_mmr`` /
``filter_candidates_trust_hard_cutoff``. Ключ чанка в разметке: ``doc_id:chunk_index``.

Подкоманды (из корня репо):

  # 1) кандидаты для ручной разметки (вопросы без разметки -> markdown + шаблон)
  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_retrieval \
      prepare-labels --questions questions.jsonl --out-dir knowledge_engine/.runs/eval

  # 2) прогон профилей (каждый в своём процессе, лог трассировки рядом)
  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_retrieval \
      run --eval-set knowledge_engine/tests/benchmarks/eval_set.jsonl \
      --out-dir knowledge_engine/.runs/eval/run1 --profiles all

  # 3) сводная таблица по уже записанным JSONL
  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_retrieval \
      summarize --out-dir knowledge_engine/.runs/eval/run1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Отключение стадии значением флага проверено по коду
# (chunk_cross_attention_mmr.py): 0 для KNEE/DEDUP означает «оставить 1 чанк»,
# поэтому «выключено» = значение, которое условие никогда не выполнит.
_CA_STAGES_OFF = {
    "RAG_SCORE_MIN_FLOOR": "0",
    "RAG_KNEE_DROP_RATIO": "10",
    "RAG_ANCHOR_THRESHOLD": "1.01",
    "RAG_CHUNK_SEMANTIC_DEDUP": "1.01",
}
_CE_UNAVAILABLE = "eval-invalid/cross-encoder-unavailable"

# pipeline: vector — top-k пула по sim×trust; prod — _apply_rerank_mmr.
# legacy_keep_best — поведение до deced6b (2026-09-04): при «всё ниже порога»
# возвращался лучший из плохих, а не пустой результат.
PROFILES: dict[str, dict[str, Any]] = {
    # --- версии проекта ---
    "v0_vector": {"pipeline": "vector", "env": {}},
    "v1_ce": {
        "pipeline": "prod",
        "env": {"LECTURE_CHUNK_CA_ENABLED": "0"},
        "legacy_keep_best": True,
    },
    "v2_ca": {"pipeline": "prod", "env": {}, "legacy_keep_best": True},
    "v4_prod": {"pipeline": "prod", "env": {}},
    # Как было до фикса search_rag_chunk_rows (векторы чанков не доходили до CA).
    "v4_prefix": {"pipeline": "prod", "env": {}, "drop_chunk_vectors": True},
    # --- отказ cross-encoder (запасная цепочка, текущее поведение) ---
    "ce_chain": {"pipeline": "prod", "env": {"LECTURE_CHUNK_CA_ENABLED": "0"}},
    "ce_fallback": {
        "pipeline": "prod",
        "env": {
            "LECTURE_CHUNK_CA_ENABLED": "0",
            "RAG_CROSS_ENCODER_MODEL": _CE_UNAVAILABLE,
        },
    },
    # --- абляция стадий основного пути (v4_prod = все стадии) ---
    "ca_bare": {"pipeline": "prod", "env": dict(_CA_STAGES_OFF)},
    "ca_cutoffs": {
        "pipeline": "prod",
        "env": {
            "RAG_ANCHOR_THRESHOLD": "1.01",
            "RAG_CHUNK_SEMANTIC_DEDUP": "1.01",
        },
    },
    "ca_anchor": {"pipeline": "prod", "env": {"RAG_CHUNK_SEMANTIC_DEDUP": "1.01"}},
}


def _chunk_key(doc_id: str, chunk_index: int) -> str:
    return f"{doc_id}:{int(chunk_index or 0)}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _collect_pool(query: str) -> list[Any]:
    """Глобальный пул rag_chunks (тот же код, что в проде, scope=None)."""
    from knowledge_engine.src.adapters.search_providers.openalex_evaluator import (
        filter_candidates_trust_hard_cutoff,
    )
    from knowledge_engine.src.shared.retrieval.lecture_rag_context import (
        _append_fine_rag_chunk_candidates,
    )

    pool: list[Any] = []
    _append_fine_rag_chunk_candidates(query, pool, set(), scope=None, node_id="eval")
    pool, _dropped = filter_candidates_trust_hard_cutoff(pool)
    return pool


def _install_legacy_keep_best() -> None:
    """Эмуляция поведения до deced6b для основного пути и CE-цепочки."""
    from knowledge_engine.src.shared.retrieval import (
        chunk_cross_attention_mmr as ca_mod,
    )
    from knowledge_engine.src.shared.retrieval import lecture_context_rerank as ce_mod
    from knowledge_engine.src.shared.retrieval import lecture_rag_context as lrc_mod

    orig_knee = ca_mod.filter_pool_by_knee_cutoff

    def knee_keep_best(entries, **kwargs):
        kept = orig_knee(entries, **kwargs)
        if not kept and entries:
            return [max(entries, key=lambda e: e.relevance)]
        return kept

    ca_mod.filter_pool_by_knee_cutoff = knee_keep_best

    orig_div = lrc_mod.diversify_lecture_candidates_sync

    def diversify_keep_best(query, candidates):
        out = orig_div(query, candidates)
        if out or not candidates:
            return out
        saved = ce_mod.LECTURE_RAG_CE_MIN_SCORE
        ce_mod.LECTURE_RAG_CE_MIN_SCORE = -1.0
        try:
            return orig_div(query, candidates)
        finally:
            ce_mod.LECTURE_RAG_CE_MIN_SCORE = saved

    lrc_mod.diversify_lecture_candidates_sync = diversify_keep_best


_PATH_LOG: list[tuple[int, str]] = []


def _install_path_probe() -> None:
    """Записывает, какая ветка _apply_rerank_mmr реально вернула результат.

    Обёртки ставятся до _install_legacy_keep_best, чтобы видеть итог ветки.
    """
    from knowledge_engine.src.shared.retrieval import lecture_rag_context as lrc_mod

    def wrap(name: str, label: str) -> None:
        orig = getattr(lrc_mod, name)

        def probe(*a, **kw):
            out = orig(*a, **kw)
            if out:
                # id(): поток CA, отвалившийся по таймауту, может дописать
                # метку позже — сопоставляем по объекту, а не по порядку.
                _PATH_LOG.append((id(out), label))
            return out

        setattr(lrc_mod, name, probe)

    wrap("cross_attention_select_lecture_candidates_sync", "ca")
    wrap("diversify_lecture_candidates_sync", "ce")
    wrap("fallback_dedupe_candidates", "legacy_dedupe")


def _ranked_keys(selected: list[Any], path: str) -> list[str]:
    """Ключи в порядке релевантности.

    Основной путь (CA) переставляет выдачу (lost-in-the-middle) — для него
    ранжируем по retrieval_score; остальные ветки отдают порядок как есть.
    """
    ordered = (
        sorted(selected, key=lambda c: float(c.retrieval_score), reverse=True)
        if path == "ca"
        else list(selected)
    )
    return [_chunk_key(c.doc_id or c.source_id, c.chunk_index) for c in ordered]


def _score_question(q: dict[str, Any], keys: list[str], k: int) -> dict[str, Any]:
    top = keys[:k]
    if q.get("unanswerable"):
        return {"empty": not keys}
    rel = set(q.get("relevant_chunks") or [])
    rel_docs = set(q.get("relevant_docs") or []) or {r.split(":")[0] for r in rel}
    if not rel and not rel_docs:
        # Вопрос ещё не размечен — не путать «нет разметки» с нулевым качеством.
        return {"recall": None, "precision": None, "mrr": None, "doc_recall": None}
    hits = [key for key in top if key in rel]
    rr = 0.0
    for i, key in enumerate(top, 1):
        if key in rel:
            rr = 1.0 / i
            break
    top_docs = {key.split(":")[0] for key in top}
    return {
        "recall": len(set(hits)) / len(rel) if rel else None,
        "precision": (len(hits) / len(top) if top else 0.0) if rel else None,
        "mrr": rr if rel else None,
        "doc_recall": len(top_docs & rel_docs) / len(rel_docs) if rel_docs else None,
    }


async def _run_profile(args: argparse.Namespace) -> int:
    from knowledge_engine.scripts.benchmarks.benchmark_gemma_chunk_sizes import (
        _estimate_tokens,
    )
    from knowledge_engine.src.shared.ml_runtime.ml_memory_guard import (
        rag_request_scope,
    )
    from knowledge_engine.src.shared.retrieval.lecture_rag_context import (
        _apply_rerank_mmr,
    )

    spec = PROFILES[args.profile]
    _install_path_probe()
    if spec.get("legacy_keep_best"):
        _install_legacy_keep_best()
    questions = _read_jsonl(Path(args.eval_set))
    out_path = Path(args.out_dir) / f"{args.profile}.jsonl"
    k = int(args.k)

    async with rag_request_scope():
        # Прогрев BGE-M3 / CE до замеров (холодный старт не считаем).
        warm = await asyncio.to_thread(_collect_pool, "warmup query")
        if spec["pipeline"] == "prod" and warm:
            await _apply_rerank_mmr("warmup query", warm)

        with out_path.open("w", encoding="utf-8") as fh:
            for q in questions:
                query = str(q["question"])
                t0 = time.perf_counter()
                pool = await asyncio.to_thread(_collect_pool, query)
                if spec.get("drop_chunk_vectors"):
                    for c in pool:
                        c.chunk_vector = None
                t1 = time.perf_counter()
                _PATH_LOG.clear()
                if spec["pipeline"] == "vector":
                    selected = pool[:k]
                else:
                    selected = await _apply_rerank_mmr(query, pool) if pool else []
                t2 = time.perf_counter()
                if not selected:
                    path = "empty"
                elif spec["pipeline"] == "vector":
                    path = "vector"
                else:
                    path = next(
                        (lb for oid, lb in _PATH_LOG if oid == id(selected)),
                        "unknown",
                    )
                keys = _ranked_keys(selected, path)
                context = "\n\n---\n\n".join((c.plain or "") for c in selected)
                row = {
                    "id": q.get("id"),
                    "profile": args.profile,
                    "kind": q.get("kind", ""),
                    "qtype": q.get("qtype", ""),
                    "unanswerable": bool(q.get("unanswerable")),
                    "path": path,
                    "pool_size": len(pool),
                    "selected": keys,
                    # Тексты — для judge-retrieval (eval_dialog_quality.py).
                    "selected_texts": {
                        _chunk_key(c.doc_id or c.source_id, c.chunk_index): (
                            c.plain or ""
                        )[:2000]
                        for c in selected
                    },
                    "n_selected": len(keys),
                    "context_chars": len(context),
                    "context_tokens_est": _estimate_tokens(context) if context else 0,
                    "collect_ms": round((t1 - t0) * 1000, 1),
                    "select_ms": round((t2 - t1) * 1000, 1),
                    **_score_question(q, keys, k),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    f"[{args.profile}] {q.get('id')} path={path} n={len(keys)} "
                    f"select={row['select_ms']}ms"
                )
    return 0


def _spawn_profiles(args: argparse.Namespace) -> int:
    names = list(PROFILES) if args.profiles == "all" else args.profiles.split(",")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for name in names:
        if name not in PROFILES:
            print(f"unknown profile: {name}", file=sys.stderr)
            return 2
        env = dict(os.environ)
        env.update(PROFILES[name]["env"])
        env.update(
            {
                "LECTURE_CHUNK_CA_TOP_K": str(args.k),
                "LECTURE_RAG_MMR_TOP_K": str(args.k),
                "LOG_TO_FILE": "true",
                "LOG_FILE_PATH": str(out_dir / f"{name}.trace.log"),
            }
        )
        cmd = [
            sys.executable,
            "-m",
            "knowledge_engine.scripts.benchmarks.eval_retrieval",
            "run-one",
            "--profile",
            name,
            "--eval-set",
            args.eval_set,
            "--out-dir",
            str(out_dir),
            "--k",
            str(args.k),
        ]
        print(f"▶ {name} {PROFILES[name]['env']}")
        rc = subprocess.call(cmd, env=env) or rc
    (out_dir / "profiles.json").write_text(
        json.dumps({n: PROFILES[n] for n in names}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _summarize(out_dir)
    return rc


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 3) if vals else None


def _summarize(out_dir: Path) -> None:
    summary: dict[str, Any] = {}
    lines = [
        "| Профиль | Срез | N | Recall@k | Precision@k | MRR | DocRecall@k "
        "| Пусто на «нет ответа» | Контекст, ток | Отбор p50/p95, мс |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for path in sorted(out_dir.glob("*.jsonl")):
        rows = _read_jsonl(path)
        name = path.stem
        for cut in ("all", "code", "prose"):
            sub = [r for r in rows if cut == "all" or r.get("kind") == cut]
            if not sub:
                continue
            ans = [r for r in sub if not r["unanswerable"]]
            una = [r for r in sub if r["unanswerable"]]
            sel = [float(r["select_ms"]) for r in sub]
            agg = {
                "n": len(sub),
                "recall": _mean([r.get("recall") for r in ans]),
                "precision": _mean([r.get("precision") for r in ans]),
                "mrr": _mean([r.get("mrr") for r in ans]),
                "doc_recall": _mean([r.get("doc_recall") for r in ans]),
                "empty_on_unanswerable": (
                    round(sum(r["empty"] for r in una) / len(una), 3) if una else None
                ),
                "context_tokens_mean": _mean([r["context_tokens_est"] for r in sub]),
                "select_ms_p50": _pct(sel, 0.5),
                "select_ms_p95": _pct(sel, 0.95),
                "collect_ms_p50": _pct([float(r["collect_ms"]) for r in sub], 0.5),
            }
            summary.setdefault(name, {})[cut] = agg
            lines.append(
                f"| {name} | {cut} | {agg['n']} | {agg['recall']} | {agg['precision']} "
                f"| {agg['mrr']} | {agg['doc_recall']} | {agg['empty_on_unanswerable']} "
                f"| {agg['context_tokens_mean']} "
                f"| {agg['select_ms_p50']:.0f} / {agg['select_ms_p95']:.0f} |"
            )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    table = "\n".join(lines)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


def _prepare_labels(args: argparse.Namespace) -> int:
    """Пул кандидатов на вопрос (по убыванию sim×trust) — для ручной разметки.

    Все профили выбирают из одного и того же пула, поэтому разметки топа пула
    достаточно, чтобы покрыть выдачу любого профиля.
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = _read_jsonl(Path(args.questions))
    md: list[str] = ["# Кандидаты для разметки\n"]
    template: list[str] = []
    for q in questions:
        pool = _collect_pool(str(q["question"]))
        md.append(f"## {q.get('id')} · {q.get('kind', '')} · {q['question']}\n")
        for c in pool[: args.top]:
            key = _chunk_key(c.doc_id or c.source_id, c.chunk_index)
            preview = " ".join((c.plain or "").split())[: args.preview]
            md.append(
                f"- `{key}` sim×trust={c.retrieval_score:.3f} · "
                f"{c.source_title[:80]} (chunk {c.chunk_index}/{c.chunks_in_doc})\n"
                f"  > {preview}\n"
            )
        base = {
            "relevant_chunks": [],
            "relevant_docs": [],
            "key_facts": [],
            "unanswerable": False,
        }
        base.update(q)
        template.append(json.dumps(base, ensure_ascii=False))
        print(f"{q.get('id')}: pool={len(pool)}")
    (out_dir / "labels_candidates.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "eval_set.template.jsonl").write_text(
        "\n".join(template) + "\n", encoding="utf-8"
    )
    print(f"→ {out_dir / 'labels_candidates.md'}")
    return 0


# --------------------------------------------------------------------------- AST vs linear


def _c_functions(source: str, lang: str) -> list[dict[str, Any]]:
    """Функции tree-sitter: имя, полный текст, строка сигнатуры, комментарий над ней."""
    from knowledge_engine.src.domains.ingestion.article_ingestion.ast_code_chunker import (
        parser_for_language,
    )

    src = source.encode("utf-8")
    root = parser_for_language(lang).parse(src).root_node
    out: list[dict[str, Any]] = []

    def name_of(node) -> str:
        decl = node.child_by_field_name("declarator")
        while decl is not None and decl.type != "identifier":
            nxt = decl.child_by_field_name("declarator")
            if nxt is None:
                ids = [c for c in decl.children if c.type == "identifier"]
                return src[ids[0].start_byte : ids[0].end_byte].decode() if ids else ""
            decl = nxt
        return src[decl.start_byte : decl.end_byte].decode() if decl is not None else ""

    def walk(node) -> None:
        for i, ch in enumerate(node.children):
            if ch.type == "function_definition":
                text = src[ch.start_byte : ch.end_byte].decode(
                    "utf-8", errors="replace"
                )
                name = name_of(ch)
                sig = next((ln for ln in text.splitlines() if f"{name}(" in ln), "")
                prev = node.children[i - 1] if i > 0 else None
                comment = ""
                if (
                    prev is not None
                    and prev.type == "comment"
                    and ch.start_point[0] - prev.end_point[0] <= 1
                ):
                    comment = src[prev.start_byte : prev.end_byte].decode(
                        "utf-8", errors="replace"
                    )
                out.append(
                    {
                        "name": name,
                        "text": text.strip(),
                        "sig": sig.strip(),
                        "comment": comment,
                        "lines": text.count("\n") + 1,
                    }
                )
            else:
                walk(ch)

    walk(root)
    return out


def _chunk_variants(source: str, url: str) -> dict[str, list[str]]:
    from knowledge_engine.src.domains.ingestion.article_ingestion import (
        ast_code_chunker as ac,
    )
    from knowledge_engine.src.domains.ingestion.article_ingestion.raw_source import (
        wrap_raw_source_linear,
    )

    lang = ac.language_from_url(url) or "c"
    src = source.replace("\r\n", "\n").encode("utf-8")
    root = ac.parser_for_language(lang).parse(src).root_node
    return {
        "linear": list(wrap_raw_source_linear(source, url).paragraph_map.values()),
        "ast_prod": list(ac.AstCodeChunker().wrap(source, url).paragraph_map.values()),
        # Гипотетический вариант: те же единицы и упаковка, но без отказа всего
        # файла из-за ERROR-узла tree-sitter и функций длиннее MAX_FUNCTION_LINES.
        "ast_tolerant": ac._pack_units(ac._top_level_units(src, root)),
    }


def _clean_comment(comment: str) -> str:
    body = re.sub(r"^/\*+|\*+/$", "", comment.strip())
    return " ".join(ln.strip().lstrip("*").strip() for ln in body.splitlines()).strip()


def cmd_ast_compare(args: argparse.Namespace) -> int:
    import random

    import numpy as np

    from knowledge_engine.src.domains.ingestion.article_ingestion.ast_code_chunker import (
        AstCodeChunker,
    )
    from knowledge_engine.src.shared.ml_runtime.bge_m3_embed import embed_texts_bge_m3

    rng = random.Random(7)
    files = sorted(Path(args.src_dir).glob("*.c"))
    results: dict[str, dict[str, list[float]]] = {}
    lines = [
        "| Файл | Вариант | Чанков | Медиана, симв. | Функций разрезано | AST применён |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f in files:
        source = f.read_text(encoding="utf-8", errors="replace")
        url = f"https://example.invalid/{f.name}"
        funcs = [
            fn for fn in _c_functions(source, "c") if fn["lines"] >= 5 and fn["sig"]
        ]
        variants = _chunk_variants(source, url)
        try:
            AstCodeChunker()._wrap_ast(source, url)
            ast_applied = "да"
        except Exception as exc:
            ast_applied = f"нет ({exc})"[:60]
        queries = [fn for fn in funcs if len(_clean_comment(fn["comment"])) >= 60]
        rng.shuffle(queries)
        queries = queries[: args.max_queries]
        for name, chunks in variants.items():
            split = sum(not any(fn["text"] in c for c in chunks) for fn in funcs)
            lens = sorted(len(c) for c in chunks)
            lines.append(
                f"| {f.name} | {name} | {len(chunks)} | {lens[len(lens) // 2] if lens else 0} "
                f"| {split}/{len(funcs)} ({100 * split / max(1, len(funcs)):.0f}%) | {ast_applied if name == 'ast_prod' else ''} |"
            )
            st = results.setdefault(
                name,
                {"split": [], "hit1": [], "recall4": [], "complete4": [], "mrr": []},
            )
            st["split"] += [
                float(not any(fn["text"] in c for c in chunks)) for fn in funcs
            ]
            if not queries:
                continue
            # Комментарий-запрос убираем из индекса, иначе поиск найдёт его дословно.
            indexed = list(chunks)
            for q in queries:
                indexed = [c.replace(q["comment"], "") for c in indexed]
            cvecs = np.asarray(
                embed_texts_bge_m3([c[:8000] for c in indexed]), dtype=np.float64
            )
            qvecs = np.asarray(
                embed_texts_bge_m3(
                    [_clean_comment(q["comment"])[:2000] for q in queries]
                ),
                dtype=np.float64,
            )
            cvecs /= np.linalg.norm(cvecs, axis=1, keepdims=True) + 1e-12
            qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True) + 1e-12
            for q, qv in zip(queries, qvecs):
                order = list(np.argsort(-(cvecs @ qv)))
                rel = {i for i, c in enumerate(indexed) if q["sig"] in c}
                full = {i for i, c in enumerate(chunks) if q["text"] in c}
                top = order[:4]
                rank = next((r for r, i in enumerate(order, 1) if i in rel), None)
                st["hit1"].append(float(bool(order) and order[0] in rel))
                st["recall4"].append(float(any(i in rel for i in top)))
                st["complete4"].append(float(any(i in full for i in top)))
                st["mrr"].append(1.0 / rank if rank else 0.0)
        print(
            f"{f.name}: funcs={len(funcs)} queries={len(queries)} ast_applied={ast_applied}"
        )
    lines += [
        "",
        "| Вариант | Запросов | Hit@1 | Recall@4 | Функция целиком в топ-4 | MRR | Функций разрезано |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, st in results.items():

        def m(k: str, st: dict = st) -> str:
            return f"{statistics.fmean(st[k]):.2f}" if st[k] else "—"

        lines.append(
            f"| {name} | {len(st['hit1'])} | {m('hit1')} | {m('recall4')} | {m('complete4')} "
            f"| {m('mrr')} | {100 * statistics.fmean(st['split']):.0f}% |"
        )
    table = "\n".join(lines) + "\n"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ast_compare.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


def cmd_ml_memory(_args: argparse.Namespace) -> int:
    """Память процесса после загрузки BGE-M3 и Cross-Encoder (тот же код, что в worker)."""
    import resource

    import torch

    from knowledge_engine.src.rag_gateway.cross_encoder import score_relevance_pairs
    from knowledge_engine.src.shared.ml_runtime.bge_m3_embed import embed_texts_bge_m3

    def snap(stage: str) -> str:
        # macOS: ru_maxrss в байтах (на Linux — в КБ).
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024
        mps = (
            torch.mps.driver_allocated_memory() / 1024 / 1024
            if torch.backends.mps.is_available()
            else 0.0
        )
        return f"| {stage} | {peak_mb:.0f} | {mps:.0f} |"

    rows = [
        "| Этап | Пиковый RSS, МБ | MPS driver, МБ |",
        "| --- | --- | --- |",
        snap("старт"),
    ]
    t0 = time.perf_counter()
    embed_texts_bge_m3(["warmup"])
    rows.append(snap(f"BGE-M3 загружен ({time.perf_counter() - t0:.1f} с)"))
    t0 = time.perf_counter()
    embed_texts_bge_m3(["x " * 3000] * 16)
    rows.append(snap(f"BGE-M3: 16 × ~6000 симв. ({time.perf_counter() - t0:.1f} с)"))
    t0 = time.perf_counter()
    score_relevance_pairs("warmup", ["warmup text"])
    rows.append(snap(f"+ Cross-Encoder загружен ({time.perf_counter() - t0:.1f} с)"))
    t0 = time.perf_counter()
    score_relevance_pairs("query", ["y " * 1000] * 61)
    rows.append(snap(f"CE: 61 пара ({time.perf_counter() - t0:.1f} с)"))
    print("\n".join(rows))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("prepare-labels")
    pl.add_argument("--questions", required=True)
    pl.add_argument("--out-dir", required=True)
    pl.add_argument("--top", type=int, default=15)
    pl.add_argument("--preview", type=int, default=400)

    for name in ("run", "run-one"):
        r = sub.add_parser(name)
        r.add_argument("--eval-set", required=True)
        r.add_argument("--out-dir", required=True)
        r.add_argument("--k", type=int, default=4)
        if name == "run":
            r.add_argument("--profiles", default="all", help="all | p1,p2,…")
        else:
            r.add_argument("--profile", required=True, choices=list(PROFILES))

    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", required=True)

    sub.add_parser("ml-memory", help="RSS/MPS after loading BGE-M3 and Cross-Encoder")

    a = sub.add_parser(
        "ast-compare", help="AST vs linear chunking on C sources (in-memory)"
    )
    a.add_argument("--src-dir", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--max-queries", type=int, default=25)

    args = p.parse_args()
    if args.cmd == "prepare-labels":
        return _prepare_labels(args)
    if args.cmd == "run":
        return _spawn_profiles(args)
    if args.cmd == "run-one":
        return asyncio.run(_run_profile(args))
    if args.cmd == "ml-memory":
        return cmd_ml_memory(args)
    if args.cmd == "ast-compare":
        return cmd_ast_compare(args)
    _summarize(Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
