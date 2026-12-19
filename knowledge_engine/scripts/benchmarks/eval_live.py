r"""Живые прогоны тьютора на КОПИЯХ курсов (eval_copy_*) — данные пользователя не трогаются.

Подкоманды (из корня репо; стек должен быть поднят: API + worker):

  # 1) копии курсов в skill_tree_curricula.json (бэкап рядом, active_curriculum_id не меняется)
  PYTHONPATH=. ./.venv/bin/python -m knowledge_engine.scripts.benchmarks.eval_live \
      copy-curricula --backup-dir <dir> indexes_and_data_structures python_internals_and_memory

  # 2) сессии: init → [mode:lecture] → исторические реплики ученика той же ноды
  ... sessions --out knowledge_engine/.runs/eval/live/sessions.jsonl \
      --node indexes_and_data_structures:b_tree_indexes:4 --node python_internals_and_memory:gil_internals:0

  # 3) нагрузка: N параллельных ходов на N разных нодах копий (ноды предварительно init)
  ... load --out knowledge_engine/.runs/eval/live/load.jsonl --levels 1,5,10,15 \
      --curriculum indexes_and_data_structures --curriculum python_internals_and_memory

  # 4) уборка: удалить eval_copy_* курсы и их сессии (бэкап рядом)
  ... cleanup --backup-dir <dir>
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS = REPO_ROOT / "knowledge_engine" / ".runs"
CURRICULA = RUNS / "skill_tree_curricula.json"
SESSIONS = RUNS / "node_deep_dive_sessions.json"
PREFIX = "eval_copy_"
API = "http://127.0.0.1:8765/api/v1"
JOB_TIMEOUT_SEC = 900.0


def _pctl(values: list[float], q: float) -> float:
    """Ближайший ранг; 0 для пустого списка."""
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def _copy_id(cid: str) -> str:
    return f"{PREFIX}{cid}"[:80]


def _backup(paths: list[Path], backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S")
    for p in paths:
        if p.exists():
            dst = backup_dir / f"{p.name}.{stamp}.json"
            shutil.copy2(p, dst)
            print(f"backup: {dst}")


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def cmd_copy(args: argparse.Namespace) -> int:
    """Добавляет только новые записи eval_copy_*; active_curriculum_id не трогаем."""
    _backup([CURRICULA], Path(args.backup_dir))
    doc = json.loads(CURRICULA.read_text(encoding="utf-8"))
    items = doc.get("curricula") or []
    have = {c.get("curriculum_id") for c in items}
    for cid in args.curricula:
        src = next((c for c in items if c.get("curriculum_id") == cid), None)
        if src is None:
            print(f"нет курса {cid}")
            return 1
        new_id = _copy_id(cid)
        if new_id in have:
            print(f"уже есть {new_id}")
            continue
        rec = copy.deepcopy(src)
        rec["curriculum_id"] = new_id
        rec["title"] = f"[eval] {rec.get('title', '')}"
        if isinstance(rec.get("graph"), dict):
            rec["graph"]["curriculum_id"] = new_id
        rec["created_at"] = rec["updated_at"] = datetime.now().isoformat()
        items.append(rec)
        print(f"copy: {cid} → {new_id}")
    doc["curricula"] = items
    _atomic_write(CURRICULA, doc)
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    _backup([CURRICULA, SESSIONS], Path(args.backup_dir))
    doc = json.loads(CURRICULA.read_text(encoding="utf-8"))
    before = len(doc.get("curricula") or [])
    doc["curricula"] = [
        c
        for c in doc.get("curricula") or []
        if not str(c.get("curriculum_id", "")).startswith(PREFIX)
    ]
    _atomic_write(CURRICULA, doc)
    sess = json.loads(SESSIONS.read_text(encoding="utf-8"))
    keys = [k for k in sess if k.startswith(PREFIX)]
    for k in keys:
        sess.pop(k)
    _atomic_write(SESSIONS, sess)
    print(
        f"curricula removed: {before - len(doc['curricula'])}; session keys removed: {len(keys)}"
    )
    return 0


def _node_data(cid: str, nid: str) -> dict[str, Any]:
    from knowledge_engine.src.domains.grounding.schemas import NodeDataInput

    doc = json.loads(CURRICULA.read_text(encoding="utf-8"))
    rec = next(c for c in doc["curricula"] if c["curriculum_id"] == cid)
    node = next(n for n in rec["graph"]["nodes"] if n.get("node_id") == nid)
    fields = set(NodeDataInput.model_fields)
    data = {k: v for k, v in node.items() if k in fields}
    data["core_concepts"] = list(data.get("core_concepts") or [])[:8]
    return NodeDataInput.model_validate(data).model_dump()


async def _run_job(
    client: httpx.AsyncClient, path: str, body: dict[str, Any]
) -> dict[str, Any]:
    """POST → (200 готово | 202 job_id) → опрос work-jobs. Возвращает тайминг и статус."""
    t0 = time.perf_counter()
    out: dict[str, Any] = {"path": path}
    try:
        r = await client.post(f"{API}{path}", json=body, timeout=120)
        if r.status_code >= 400:
            out.update(status="http_error", code=r.status_code, detail=r.text[:300])
            return out
        data = r.json()
        job_id = data.get("job_id")
        out["job_id"] = job_id
        while job_id:
            if time.perf_counter() - t0 > JOB_TIMEOUT_SEC:
                out["status"] = "timeout"
                break
            await asyncio.sleep(1.0)
            jr = (await client.get(f"{API}/work-jobs/{job_id}", timeout=30)).json()
            if jr.get("status") in ("completed", "failed"):
                out["status"] = jr["status"]
                out["error"] = (jr.get("error") or "")[:300]
                data = jr.get("result") or {}
                break
        else:
            out["status"] = "completed"
        res = data if isinstance(data, dict) else {}
        out["tutor_text_len"] = len(
            str(res.get("tutor_message") or res.get("message") or "")
        )
        out["result_keys"] = sorted(res.keys())[:20]
    except Exception as exc:  # сеть/таймаут — фиксируем, не падаем
        out.update(status="exception", error=f"{type(exc).__name__}: {exc}"[:300])
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out


def _history_user_messages(cid: str, nid: str, n: int) -> list[str]:
    sess = json.loads(SESSIONS.read_text(encoding="utf-8"))
    hist = (sess.get(f"{cid}::{nid}") or {}).get("history") or []
    msgs = [
        m["content"]
        for m in hist
        if m.get("role") == "user" and len(m.get("content", "")) >= 20
    ]
    return msgs[:n]


async def _sessions(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient() as client:
        with out_path.open("a", encoding="utf-8") as fh:
            for spec in args.node:
                cid, nid, n_turns = spec.split(":")
                copy_cid = _copy_id(cid)
                node = _node_data(copy_cid, nid)
                steps: list[tuple[str, str]] = [
                    ("init", ""),
                    ("chat", "[mode:lecture]"),
                ]
                steps += [
                    ("chat", m) for m in _history_user_messages(cid, nid, int(n_turns))
                ]
                for i, (action, msg) in enumerate(steps):
                    body: dict[str, Any] = {
                        "curriculum_id": copy_cid,
                        "node_data": node,
                    }
                    if action == "chat":
                        body["user_message"] = msg
                    res = await _run_job(client, f"/node/{action}", body)
                    row = {
                        "node": f"{copy_cid}:{nid}",
                        "step": i,
                        "action": action,
                        "message": msg[:120],
                        **res,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(
                        f"{copy_cid}:{nid} step={i} {action} {res.get('status')} {res.get('latency_s')}s"
                    )
    return 0


async def _load(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(CURRICULA.read_text(encoding="utf-8"))
    targets: list[tuple[str, str]] = []
    if args.existing_sessions:
        # Только ноды с уже созданной сессией: init/chat новой ноды может запустить
        # Grounding Gate (Exa + ingest в общую rag_chunks) — в нагрузку это не берём.
        sess = json.loads(SESSIONS.read_text(encoding="utf-8"))
        targets = [tuple(k.split("::", 1)) for k in sess if k.startswith(PREFIX)]  # type: ignore[misc]
        args.skip_init = True
    for cid in args.curriculum:
        rec = next(c for c in doc["curricula"] if c["curriculum_id"] == _copy_id(cid))
        targets += [(rec["curriculum_id"], n["node_id"]) for n in rec["graph"]["nodes"]]
    levels = [int(x) for x in args.levels.split(",")]
    need = max(levels)
    targets = targets[:need]
    if len(targets) < need:
        print(f"нод в копиях {len(targets)} < {need}")
        return 1
    msg = args.message
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64)) as client:
        if not args.skip_init:
            # init нод последовательно: в замер нагрузки не входит.
            for cid, nid in targets:
                r = await _run_job(
                    client,
                    "/node/init",
                    {"curriculum_id": cid, "node_data": _node_data(cid, nid)},
                )
                print(f"init {cid}:{nid} {r.get('status')} {r.get('latency_s')}s")
        with out_path.open("a", encoding="utf-8") as fh:
            for level in levels:
                batch = targets[:level]
                t0 = time.perf_counter()
                results = await asyncio.gather(
                    *[
                        _run_job(
                            client,
                            "/node/chat",
                            {
                                "curriculum_id": cid,
                                "node_data": _node_data(cid, nid),
                                "user_message": msg,
                            },
                        )
                        for cid, nid in batch
                    ]
                )
                wall = time.perf_counter() - t0
                for (cid, nid), res in zip(batch, results):
                    fh.write(
                        json.dumps(
                            {
                                "level": level,
                                "node": f"{cid}:{nid}",
                                "wall_s": round(wall, 1),
                                **res,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                lat = [
                    r["latency_s"] for r in results if r.get("status") == "completed"
                ]
                errs = sum(r.get("status") != "completed" for r in results)
                print(
                    f"level={level} wall={wall:.0f}s p50={_pctl(lat, .5)}s p95={_pctl(lat, .95)}s errors={errs}/{level}"
                )
                await asyncio.sleep(args.pause)
    return 0


def cmd_load_summary(args: argparse.Namespace) -> int:
    rows = [json.loads(x) for x in Path(args.out).read_text().splitlines() if x]
    print(
        "| Параллельно | Ходов | p50, с | p95, с | max, с | Ошибок/таймаутов | Время ступени, с |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for level in sorted({r["level"] for r in rows}):
        sub = [r for r in rows if r["level"] == level]
        lat = sorted(r["latency_s"] for r in sub if r.get("status") == "completed")
        errs = sum(r.get("status") != "completed" for r in sub)
        print(
            f"| {level} | {len(sub)} | {_pctl(lat, .5)} | {_pctl(lat, .95)} | {max(lat) if lat else 0} | {errs} | {sub[0]['wall_s']} |"
        )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy-curricula")
    c.add_argument("--backup-dir", required=True)
    c.add_argument("curricula", nargs="+")
    s = sub.add_parser("sessions")
    s.add_argument("--out", required=True)
    s.add_argument(
        "--node", action="append", required=True, help="cid:nid:n_history_turns"
    )
    ld = sub.add_parser("load")
    ld.add_argument("--out", required=True)
    ld.add_argument("--curriculum", action="append", default=[])
    ld.add_argument(
        "--existing-sessions",
        action="store_true",
        help="use only eval_copy_* nodes that already have a session; implies --skip-init",
    )
    ld.add_argument("--levels", default="1,5,10,15")
    ld.add_argument(
        "--message", default="Объясни, пожалуйста, ключевую идею этой темы на примере."
    )
    ld.add_argument("--pause", type=float, default=20.0)
    ld.add_argument("--skip-init", action="store_true")
    ls = sub.add_parser("load-summary")
    ls.add_argument("--out", required=True)
    cl = sub.add_parser("cleanup")
    cl.add_argument("--backup-dir", required=True)
    args = p.parse_args()
    if args.cmd == "copy-curricula":
        return cmd_copy(args)
    if args.cmd == "cleanup":
        return cmd_cleanup(args)
    if args.cmd == "load-summary":
        return cmd_load_summary(args)
    return asyncio.run(_sessions(args) if args.cmd == "sessions" else _load(args))


if __name__ == "__main__":
    raise SystemExit(main())
