"""HelpPilot — Streamlit demo UI (two roles, async approval).

This single app serves TWO different humans, switched via the sidebar role toggle —
because in reality a customer never approves their own refund:

  👤 客户  — chats with the agent. When the AI proposes a sensitive action
                 (a refund), the customer is told a specialist will review it and
                 the conversation ENDS for them; they are never blocked. Later,
                 once staff decide, the outcome shows up as a follow-up message.

  🧑‍💼 员工    — sees the pending-approval QUEUE (the `approvals` table). Each item
                 shows what the AI proposed, with full context, and Approve/Reject
                 resumes that durable thread out-of-band via Command(resume=...).

This works because LangGraph's interrupt() pauses the run to the SQLite checkpoint
(keyed by thread_id) and returns control right away, so the staff decision can
happen seconds or hours later, from this other view or process.

Run:  streamlit run app.py
"""
from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from helppilot import config, db, graph, test_records
from helppilot.ui_text import display_text

st.set_page_config(page_title="智能客服助手", page_icon="💬", layout="wide")
st.markdown("<style>" + (Path(__file__).parent / "assets/workbench.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


# ------------------------------------------------------------- cached data ---

@st.cache_resource
def get_app():
    """Initialize durable storage once and cache the compiled agent graph."""
    db.init_db()
    from helppilot.seed import ensure_runtime_data
    ensure_runtime_data()
    return graph.get_app()


@st.cache_data
def list_customers() -> list[tuple[str, str]]:
    with db.get_conn() as conn:
        return [(r["id"], r["name"]) for r in conn.execute("SELECT id, name FROM customers ORDER BY id")]


@st.cache_data
def customer_name(customer_id: str) -> str:
    with db.get_conn() as conn:
        row = conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()
    return display_text(row["name"]) if row else customer_id


@st.cache_data
def orders_for(customer_id: str) -> list[dict]:
    with db.get_conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, item, amount, status FROM orders WHERE customer_id = ? ORDER BY id",
            (customer_id,))]


# Suggested prompt per order status, so testing is copy-paste.
_SUGGEST = {
    "lost": "我的包裹一直没有收到，订单号是 {oid}",
    "in_transit": "我的订单 {oid} 到哪里了？",
    "delivered": "订单 {oid} 我改变主意不想要了，想申请退款",
    "processing": "我的订单 {oid} 什么时候发货？",
}


def new_thread() -> None:
    """Start a fresh conversation thread for the customer view."""
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.awaiting = []      # threads parked in the staff queue
    st.session_state.last_state = {}


def actions_for_thread(thread_id: str) -> list[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT action, payload, created_at FROM actions_log WHERE thread_id = ? ORDER BY id",
            (thread_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------- state init ----

# A browser refresh/new connection creates a new batch. Normal Streamlit reruns
# and switching customer/staff keep the same batch.
if "test_batch_id" not in st.session_state:
    st.session_state.test_batch_id = uuid.uuid4().hex

if "thread_id" not in st.session_state:
    new_thread()
if "role" not in st.session_state:
    st.session_state.role = "👤 客户"

app = get_app()


# ============================================================= CUSTOMER =======

def check_for_updates() -> int:
    """Surface resolved refunds as follow-up messages (the async notification).

    For every thread we parked in the staff queue, see if it's no longer pending;
    if so, pull the final reply the graph persisted on resume and drop it into the
    chat as an assistant message. Returns how many updates were surfaced.
    """
    if not st.session_state.awaiting:
        return 0
    pending_threads = {p["thread_id"] for p in db.get_pending_approvals()}
    surfaced = 0
    still_waiting = []
    for item in st.session_state.awaiting:
        if item["thread_id"] in pending_threads:
            still_waiting.append(item)
            continue
        resp = db.latest_response_for_thread(item["thread_id"])
        if resp:
            st.session_state.messages.append({"role": "assistant", "content": "📬 " + resp["reply"]})
            surfaced += 1
        else:
            still_waiting.append(item)  # decided but not yet persisted; check again
    st.session_state.awaiting = still_waiting
    return surfaced


def render_customer(customer_id: str) -> None:
    heading, action = st.columns([3, 1], vertical_alignment="center")
    with heading:
        st.subheader("客服对话")
        st.caption("订单咨询、政策解答与售后支持")
    with action:
        if st.button("新建对话", use_container_width=True):
            new_thread()
            st.rerun()
    if missing := config.model_config_errors():
        st.error("请在 .env 中补全配置并重启：" + ", ".join(missing))
        return

    # Poll for any staff decisions that landed since the last interaction.
    check_for_updates()

    with st.container(height=460, border=False, key="chat-history"):
        if not st.session_state.messages:
            st.markdown("""<div class="welcome">
                <div class="welcome-mark"><svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H8l-5 3V6a2 2 0 0 1 2-2Z"/><path d="M7 9h10M7 13h6"/></svg></div>
                <h2>你好，有什么可以帮你？</h2>
                <p>告诉我你的问题，我会结合相关政策提供解答，需要时由人工专员接续处理。</p>
                <div class="topic-tags"><span>订单与物流</span><span>退货与退款</span><span>账户与支付</span></div>
                </div>""", unsafe_allow_html=True)
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    if st.session_state.awaiting:
        n = len(st.session_state.awaiting)
        st.info(f"⏳ 有 {n} 条请求正在等待团队处理。您可以继续咨询，处理结果将在这里通知。")
        if st.button("🔄 查看处理进度"):
            st.rerun()

    if prompt := st.chat_input("请输入订单、退款或政策相关问题……"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        thread_id = st.session_state.thread_id
        try:
            with st.spinner("正在处理，请稍候……"):
                res = test_records.capture(
                    thread_id, "提问", prompt,
                    lambda: graph.run_turn(prompt, customer_id, thread_id, app=app),
                    lambda: graph.peek_state(thread_id, app=app),
                    batch_id=st.session_state.test_batch_id,
                )
        except Exception:
            st.session_state.messages.append({"role": "assistant", "content": "处理时发生异常，详细错误已自动保存到测试记录，请导出后查看。"})
            st.session_state.last_state = {}
            st.rerun()
        st.session_state.last_state = res.get("state", {})

        if res["status"] == "interrupted":
            # Sensitive action → hand off to staff. Tell the customer it's being
            # handled (do NOT show them an approve button), park the thread in the
            # queue, and rotate to a fresh thread so they can keep chatting.
            info = res["interrupt"]
            ref = f"A-{info.get('approval_id')}"
            ack = (
                f"✅ 已核查您的请求，人工专员正在审核（编号 **{ref}**）。"
                "处理结果会在这里通知，您可以继续咨询。"
            )
            st.session_state.messages.append({"role": "assistant", "content": ack})
            st.session_state.awaiting.append({
                "thread_id": st.session_state.thread_id,
                "ref": ref,
                "order_id": info.get("order_id"),
                "amount": info.get("amount"),
            })
            st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"  # rotate
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": res["state"].get("final_reply", "（暂无回复）")})
        st.rerun()


# ================================================================ STAFF ========

def render_staff() -> None:
    st.subheader("审批工作台")
    st.caption("审核 AI 提交的退款请求：批准后执行退款，拒绝则不执行。处理结果会反馈给客户。")

    pending = db.get_pending_approvals()
    if not pending:
        st.markdown('<div class="empty-approval"><h3>所有请求已处理</h3><p>当前没有待审批的退款申请。新的申请会显示在这里。</p></div>', unsafe_allow_html=True)
        if st.button("刷新审批队列"):
            st.rerun()
        return

    st.markdown(f"**{len(pending)}** 条请求等待审批：")
    for p in pending:
        thread_id = p["thread_id"]
        payload = p["payload"]
        # Read what the AI proposed for this paused thread (no side effects).
        state = graph.peek_state(thread_id, app=app)
        cust_id = state.get("customer_id", "?")
        proposed = state.get("proposed_response", "")
        citations = state.get("citations", [])

        with st.container(border=True):
            st.markdown(
                f"### 退款 ${payload.get('amount')} — 订单 `{payload.get('order_id')}`")
            st.markdown(f"**客户：** {customer_name(cust_id)} (`{cust_id}`) · "
                        f"审批编号 **A-{p['id']}** · 会话 `{thread_id}`")
            if proposed:
                with st.expander("🤖 AI 拟定的客户回复", expanded=True):
                    st.markdown(proposed)
            if citations:
                st.caption("参考依据：" + ", ".join(f"`{c}`" for c in citations))

            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("批准退款", key=f"ap-{p['id']}", type="primary"):
                with st.spinner("正在处理退款并完成回复……"):
                    test_records.capture(
                        thread_id, "批准", "",
                        lambda: graph.resume_turn(thread_id, approved=True, decided_by="staff", app=app),
                        lambda: graph.peek_state(thread_id, app=app),
                        batch_id=st.session_state.test_batch_id,
                    )
                st.toast(f"已批准 A-{p['id']} — 已处理退款。", icon="✅")
                st.rerun()
            if c2.button("拒绝申请", key=f"rj-{p['id']}"):
                with st.spinner("正在拒绝申请并完成回复……"):
                    test_records.capture(
                        thread_id, "拒绝", "",
                        lambda: graph.resume_turn(thread_id, approved=False, decided_by="staff", app=app),
                        lambda: graph.peek_state(thread_id, app=app),
                        batch_id=st.session_state.test_batch_id,
                    )
                st.toast(f"已拒绝 A-{p['id']}.", icon="❌")
                st.rerun()


def resolve_customer() -> str:
    """Keep the demo identity internal while handling an empty database."""
    customers = list_customers()
    if not customers:
        st.warning("当前数据库没有客户数据，请先初始化演示业务数据。")
        st.code('python -c "from helppilot.seed import seed_sqlite; seed_sqlite()"', language="powershell")
        st.caption("此命令会重置示例客户、订单、工单和客户记忆。初始化后请重启应用。")
        st.stop()
    available_ids = {cid for cid, _ in customers}
    current_id = st.session_state.get("customer_id")
    new_id = current_id if current_id in available_ids else customers[0][0]
    if current_id != new_id:
        st.session_state.customer_id = new_id
        new_thread()
    return new_id


def render_insights() -> None:
    batch_id = st.session_state.test_batch_id
    records = test_records.list_records(batch_id=batch_id)
    st.markdown('<div class="panel-eyebrow">本次工作记录</div>', unsafe_allow_html=True)
    st.subheader("测试与执行")
    st.caption(f"批次 {batch_id[:8]}")
    count, pending = st.columns(2)
    count.metric("已记录", len(records))
    pending.metric("待审批", len(db.get_pending_approvals()))
    st.caption("刷新页面会开始新批次，请在刷新前导出记录。")

    st.divider()
    st.markdown("**最新执行结果**")
    state = st.session_state.get("last_state", {})
    if not state:
        st.caption("开始一次对话后，这里会显示处理结果。")
    else:
        if state.get("route"):
            st.write(display_text(state["route"]))
        if state.get("review"):
            st.caption("答复审核：" + ("通过" if state["review"].get("approved") else "未通过"))
        if state.get("citations"):
            st.caption("知识来源：" + "、".join(state["citations"]))
        with st.expander("查看执行详情"):
            if state.get("triage_reason"):
                st.caption(state["triage_reason"])
            for call in state.get("tool_calls", []):
                st.write(display_text(call["name"]))
                st.json(call.get("args", {}), expanded=False)
            if state.get("review"):
                st.json(state["review"], expanded=False)

    st.divider()
    st.markdown("**导出本批次记录**")
    st.caption("包含问题、检索原文、工具调用、审核结果和异常详情。")
    if st.button("生成最新测试记录 Excel", use_container_width=True):
        try:
            st.session_state.test_export = test_records.export_excel(batch_id=batch_id)
            st.session_state.test_export_batch = batch_id
        except ImportError:
            st.error("导出需要 openpyxl，请安装后重试。")
    if st.session_state.get("test_export") and st.session_state.get("test_export_batch") == batch_id:
        st.download_button("下载测试记录 Excel", st.session_state.test_export,
            file_name=f"Agent自动测试记录_{batch_id[:8]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True)
        st.caption("新增测试后，请重新生成再下载。")
    if records:
        with st.expander("最近记录"):
            for record in records[:5]:
                elapsed = f"{record['duration']:.2f}秒" if record['duration'] is not None else "尚未结束"
                st.markdown(f"**{record['phase']} · {record['status']}**")
                st.caption(f"#{record['id']} · {elapsed}")
    with st.expander("调用追踪设置"):
        if config.setup_tracing():
            st.caption("LangSmith 调用追踪已开启")
            st.link_button("打开 LangSmith", "https://smith.langchain.com/")
        else:
            st.caption("调用追踪未开启，不影响正常使用。可在 .env 中配置。")


with st.container(key="topbar"):
    brand, navigation = st.columns([3, 2], vertical_alignment="center")
    with brand:
        st.title("智能客服助手")
        st.caption("让咨询更清晰，让服务更简单")
    with navigation:
        st.session_state.role = st.radio(
            "工作模式", ["👤 客户", "🧑‍💼 员工"],
            index=0 if st.session_state.role == "👤 客户" else 1,
            horizontal=True, label_visibility="collapsed",
        )

is_customer = st.session_state.role == "👤 客户"
main, details = st.columns([2.7, 1], gap="large")
with main:
    if is_customer:
        customer_id = resolve_customer()
        with st.container(key="chat-panel"):
            render_customer(customer_id)
    else:
        with st.container(key="staff-panel"):
            render_staff()
with details:
    with st.container(key="insight-panel"):
        render_insights()
