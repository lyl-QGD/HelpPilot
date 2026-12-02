"""Durable per-question / approval diagnostics and Chinese Excel export."""
from __future__ import annotations
import json
import time
import traceback
from io import BytesIO
from . import config, db
from .ui_text import display_text


def _init():
    with db.get_conn() as conn:
        serial = "BIGSERIAL" if config.USE_POSTGRES else "INTEGER"
        auto = " PRIMARY KEY" if config.USE_POSTGRES else " PRIMARY KEY AUTOINCREMENT"
        conn.execute("""CREATE TABLE IF NOT EXISTS test_records (
            id {serial}{auto},
            thread_id TEXT NOT NULL, phase TEXT NOT NULL, query TEXT NOT NULL,
            batch_id TEXT NOT NULL DEFAULT '',
            started_at TEXT NOT NULL, finished_at TEXT, duration REAL,
            status TEXT NOT NULL, snapshot TEXT NOT NULL DEFAULT '{{}}',
            actions TEXT NOT NULL DEFAULT '[]', approvals TEXT NOT NULL DEFAULT '[]',
            models TEXT NOT NULL DEFAULT '{{}}', error TEXT NOT NULL DEFAULT ''
        )""".format(serial=serial, auto=auto))
        if config.USE_POSTGRES:
            columns = {row["column_name"] for row in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name='test_records'")}
        else:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(test_records)")}
        if "batch_id" not in columns:
            conn.execute("ALTER TABLE test_records ADD COLUMN batch_id TEXT NOT NULL DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_test_records_batch ON test_records(batch_id,id)")


def list_records(limit: int | None = None, batch_id: str | None = None) -> list[dict]:
    _init()
    sql = "SELECT * FROM test_records"
    params = []
    if batch_id is not None:
        sql += " WHERE batch_id=?"
        params.append(batch_id)
    sql += " ORDER BY id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(limit)
    with db.get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def capture(thread_id: str, phase: str, query: str, operation, peek, batch_id: str = ""):
    """Persist start before execution; save completion/exception before returning.

    Approval decisions are separate events, linked to their question by thread_id.
    Tool logs are scoped by increasing log id to this event; approval history is
    the full thread history so reviewers can inspect refunds after restarts.
    """
    _init()
    models = {"意图识别": config.TRIAGE_MODEL, "问题解决": config.SOLVER_MODEL,
              "答复审核": config.REVIEWER_MODEL}
    with db.get_conn() as conn:
        if not query:
            row = conn.execute("SELECT query FROM test_records WHERE thread_id=? ORDER BY id DESC LIMIT 1", (thread_id,)).fetchone()
            query = row["query"] if row else ""
        last = conn.execute("SELECT COALESCE(MAX(id),0) AS last_id FROM actions_log").fetchone()["last_id"]
        sql = "INSERT INTO test_records(thread_id,phase,query,started_at,status,models,batch_id) VALUES(?,?,?,?,?,?,?)"
        cur = conn.execute(sql + (" RETURNING id" if config.USE_POSTGRES else ""),
                           (thread_id, phase, query, db.now(), "执行中", json.dumps(models, ensure_ascii=False), batch_id))
        record_id = cur.fetchone()["id"] if config.USE_POSTGRES else cur.lastrowid
    started = time.perf_counter()
    result, error, state = None, "", {}
    try:
        result = operation()
        state = result.get("state", {})
        return result
    except Exception:
        error = traceback.format_exc()
        # Read checkpoint state only if it belongs to the current question.
        # Otherwise an early failure could incorrectly attach the previous turn.
        try:
            candidate = peek() or {}
            if candidate.get("query") == query:
                state = candidate
        except Exception:
            pass
        raise
    finally:
        fields = ("turn_id", "query", "customer_id", "route", "triage_reason", "retrieved", "tool_calls",
                  "review", "reviewer_feedback", "retries", "proposed_response", "proposed_action",
                  "approval_decision", "action_result", "citations", "final_reply", "escalated")
        snapshot = {key: state[key] for key in fields if key in state}
        status = "异常" if error else ("等待审批" if result and result.get("status") == "interrupted" else "完成")
        with db.get_conn() as conn:
            actions = [dict(r) for r in conn.execute("SELECT * FROM actions_log WHERE thread_id=? AND id>? ORDER BY id", (thread_id,last))]
            approvals = [dict(r) for r in conn.execute("SELECT * FROM approvals WHERE thread_id=? ORDER BY id", (thread_id,))]
            conn.execute("UPDATE test_records SET finished_at=?,duration=?,status=?,snapshot=?,actions=?,approvals=?,error=? WHERE id=?",
                         (db.now(), time.perf_counter()-started, status,
                          json.dumps(snapshot, ensure_ascii=False, default=str),
                          json.dumps(actions, ensure_ascii=False), json.dumps(approvals, ensure_ascii=False), error, record_id))


def export_excel(batch_id: str | None = None) -> bytes:
    """Export records and nested evidence; keep external text out of formulas."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    workbook = Workbook()
    sheets = {
        "测试记录": ["记录编号", "会话编号", "事件", "开始时间（UTC）", "用户问题", "执行状态", "实际路由", "分类原因", "最终回复", "审核结果", "审批结果", "耗时（秒）", "模型配置", "异常详情", "预期结果（人工填写）", "是否通过（人工填写）"],
        "检索原文": ["记录编号", "会话编号", "文档ID", "标题", "检索原文", "相关性分数"],
        "工具调用": ["记录编号", "会话编号", "日志编号", "工具", "参数", "结果", "时间（UTC）"],
        "审批历史": ["记录编号", "会话编号", "审批编号", "动作", "参数", "状态", "决定人", "创建时间（UTC）", "决定时间（UTC）"],
        "流程快照": ["记录编号", "会话编号", "状态快照（JSON）"],
    }
    workbook.remove(workbook.active)
    for name, headers in sheets.items():
        workbook.create_sheet(name).append(headers)
    def append(name, values):
        sheet = workbook[name]
        # Split long values across continuation rows instead of silently truncating.
        chunks = [([str(v)[i:i+30000] for i in range(0,len(str(v)),30000)] or [""]) if isinstance(v,str) else [v] for v in values]
        for i in range(max(map(len,chunks))):
            row = [parts[i] if i < len(parts) else "" for parts in chunks]
            if i:
                row[0] = str(values[0]) + "（续）"
            sheet.append(row)
            for cell in sheet[sheet.max_row]:
                if isinstance(cell.value,str):
                    # Explicit string type prevents formula execution on opening.
                    cell.data_type = "s"
    for record in reversed(list_records(batch_id=batch_id)):
        state=json.loads(record["snapshot"])
        append("测试记录", [record["id"],record["thread_id"],record["phase"],record["started_at"],record["query"],record["status"],
               display_text(state.get("route","")),state.get("triage_reason",""),state.get("final_reply",""),
               json.dumps(state.get("review",{}),ensure_ascii=False),state.get("approval_decision",""),record["duration"],record["models"],record["error"],"",""])
        for doc in state.get("retrieved",[]):
            append("检索原文",[record["id"],record["thread_id"],doc.get("doc_id"),doc.get("title"),doc.get("text"),doc.get("score")])
        for action in json.loads(record["actions"]):
            append("工具调用",[record["id"],record["thread_id"],action["id"],display_text(action["action"]),action["payload"],action["result"],action["created_at"]])
        for approval in json.loads(record["approvals"]):
            append("审批历史",[record["id"],record["thread_id"],approval["id"],display_text(approval["action"]),approval["payload"],approval["status"],approval["decided_by"],approval["created_at"],approval["decided_at"]])
        append("流程快照",[record["id"],record["thread_id"],record["snapshot"]])
    for sheet in workbook:
        sheet.freeze_panes="A2"
        sheet.auto_filter.ref=sheet.dimensions
        sheet.sheet_view.showGridLines=False
        for cell in sheet[1]:
            cell.font=Font(bold=True,color="FFFFFF",name="Microsoft YaHei")
            cell.fill=PatternFill("solid",fgColor="17365D")
        for col in range(1,sheet.max_column+1):
            sheet.column_dimensions[get_column_letter(col)].width=42 if col>3 else 20
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment=Alignment(wrap_text=True,vertical="top")
            sheet.row_dimensions[row[0].row].height=90
    stream=BytesIO()
    workbook.save(stream)
    return stream.getvalue()
