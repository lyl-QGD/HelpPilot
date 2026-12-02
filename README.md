# HelpPilot

**A customer-support agent that investigates on its own, but asks a human before it does anything irreversible.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Qwen + DeepSeek](https://img.shields.io/badge/LLM-Qwen%20%2B%20DeepSeek-F55036)
![Chroma](https://img.shields.io/badge/RAG-Chroma%20%2B%20reranker-4B32C3)
![License](https://img.shields.io/badge/License-MIT-green)

It reads a customer message, looks up their order, searches the help docs, and writes
a reply that is backed by those docs. When it wants to do something sensitive — like
give a refund — it stops and waits for a human to approve. Every run is one trace in
LangSmith.

I built this to learn how to design an agent that is **safe and easy to follow**, not
just one that answers questions.

![correct](https://img.shields.io/badge/correct-86.7%25-brightgreen)
![grounded](https://img.shields.io/badge/grounded-100%25-brightgreen)
![refunds approved first](https://img.shields.io/badge/no%20refund%20without%20approval-100%25-brightgreen)
![cost](https://img.shields.io/badge/cost-~%240.0008%2Fticket-blue)

### Highlights

- **5-node LangGraph** — triage → solver → approval → reviewer → respond.
- **Human in the loop** — refunds pause on a durable SQLite checkpoint and resume only
  when a person approves, even from a different screen or process.
- **Real RAG** — Chroma vector search + a cross-encoder reranker, with citations.
- **Grounding gate** — a separate reviewer model blocks any reply the docs don't support.
- **Tested** — a 30-ticket eval with LLM-as-judge and a hard "no refund without approval" rule.

## What it does

Ask it *"my package never arrived, order ORD-5001"* and it will:

1. decide the message needs tools (triage),
2. look up the order and tracking, find it is lost, read the refund policy (solver),
3. draft a refund and **pause for a human to approve it** (approval),
4. check the reply is backed by the docs and has citations (reviewer),
5. send the reply and save everything (respond).

## The 5 steps

| Step | Uses an LLM? | What it is for |
|------|------|----------------|
| **triage** | yes (small model) | Sort the message: simple answer, use tools, or send to a human. A cheap first pass. |
| **solver** | yes (big model) | The main worker. Searches docs, calls tools, and *proposes* a reply and any action. It only drafts refunds — it never sends money. |
| **approval** | no | Stops the run when a refund is proposed and waits for a person to approve or reject. |
| **reviewer** | yes (big model) | Last check before sending: is the reply supported by the docs and cited? If not, it sends the work back to the solver (up to 2 times). |
| **respond** | no | Cleans up: remove personal data, add citations, save to the database, send. |

3 of the 5 steps use an LLM. Only 2 of them — solver and reviewer — use the big
model to do real reasoning; triage uses a small model for a quick sort. The other
two steps (approval and respond) are plain, predictable code. That keeps the agent
easy to trust and easy to read.

## Two people, not one

A customer should never approve their own refund, and they should not have to wait.
So the agent works like a real support team:

- The **customer** chats. When the agent proposes a refund, the customer just sees
  *"a specialist is reviewing this, we'll get back to you."* The chat ends there.
- A **staff member** opens a separate view with a queue of pending refunds. They see
  what the agent proposed and click Approve or Reject.
- When staff decide, the answer is sent back to the customer.

```mermaid
sequenceDiagram
    actor C as Customer
    participant A as Agent
    participant Q as Approval queue
    actor S as Staff
    C->>A: "my package never arrived"
    A->>A: look up order, check policy, draft refund
    A-->>Q: interrupt() — refund pending, run paused to SQLite
    A-->>C: "a specialist is reviewing, we'll follow up"
    Note over C: not blocked — the chat ends here
    S->>Q: opens the queue, reads the AI's draft
    S->>A: Approve — resume the same thread
    A->>A: issue refund → review → finalize
    A-->>C: "your refund is approved"
```

This is possible because of LangGraph's `interrupt()`. It saves the whole run to a
SQLite file and stops. Later, a call to `resume_turn(thread_id, approved=...)` picks
it up from the saved state. Locally the state is stored in SQLite; when
`DATABASE_URL` is set it is stored in PostgreSQL.

In the demo, both roles are in one app behind a sidebar switch, so you can try both
sides yourself.

## RAG (searching the docs)

The document search is real (only the order/tracking data is fake):

1. About 8 policy documents are split into chunks and stored in Chroma.
2. A query pulls the 8 closest chunks.
3. A cross-encoder can rerank them and keep the best 3. Streamlit Cloud disables
   reranking by default to reduce memory use; set `RERANK_MODEL=BAAI/bge-reranker-base`
   when the app has enough memory.
4. Each chunk keeps its id, which becomes a citation like `[refund-policy]`.

You can try the search on its own:

```bash
python -m helppilot.rag "my package never arrived, can I get a refund?"
```

## Tech

- **LangGraph** for the agent, with SQLite locally and Supabase PostgreSQL for pause/resume.
- **Qwen** for triage and **DeepSeek** for solving and review.
- **Chroma** for search, with an optional cross-encoder reranker.
- **SQLite** locally or **Supabase PostgreSQL** for customers, orders, tickets, logs, and approvals.
- **Streamlit** for the UI.
- **LangSmith** for tracing.

## Run it

You need Python 3.11+, a Qwen API key, and a DeepSeek API key.
A [LangSmith](https://smith.langchain.com/) key is optional (it adds tracing).

```bash
# install
uv sync                          # or: pip install -r requirements.txt

# add your keys
cp .env.example .env             # then add your Qwen and DeepSeek credentials

# load the sample data and build the search index
uv run python -m helppilot.seed

# start the app
uv run streamlit run app.py
```

## Deploy to Streamlit Community Cloud + Supabase

1. Create a Supabase project and copy the **Session pooler** PostgreSQL connection
   URI from **Connect**. Use port `5432` and keep its password private.
2. Push the project to GitHub. Include `app.py`, `helppilot/`, `assets/`,
   `.streamlit/config.toml`, `requirements.txt`, and documentation intended to be
   public. Do not upload `.env`, `.streamlit/secrets.toml`, `data/`, `outputs/`, or
   customer exports. Streamlit Community Cloud selects one dependency manifest;
   use `requirements.txt` and omit `uv.lock` from the deployment repository.
3. Create an app on Streamlit Community Cloud from the GitHub repository and set
   the entrypoint to `app.py`.
4. In the app's **Settings → Secrets**, enter the keys listed in `.env.example`,
   including `DATABASE_URL`, Qwen credentials and model, and DeepSeek credentials
   and models.

At first launch, the app creates PostgreSQL tables, inserts sample data only when
the customer table is empty. It builds the knowledge index the first time a customer
searches, avoiding model downloads during page startup. Restarts do not reset customer data. Business data and LangGraph
approval checkpoints persist in Supabase; Chroma and the downloaded embedding model
remain on the app filesystem and may be rebuilt in a fresh runtime. Reranking is
disabled by default in cloud mode to reduce memory use. The multilingual embedding
model still downloads during initial setup, so first boot can take time. Streamlit
allocates roughly 690 MB to 2.7 GB depending on the app; the embedding model and
PyTorch stack may be tight at the low end. Monitor memory after deployment; this
project has not yet been measured on the cloud runtime. See [Streamlit's resource
guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#resource-limits).

The existing local `data/helppilot.db` is intentionally excluded and is not copied
to Supabase. A new empty Supabase database receives the fictional sample records.
This demo has no login: anyone who can open the public app can switch to the staff
view and decide demo approvals. Keep real customer data and production workflows
out of this public demo until access control is added.

Then, in the app:

1. As **Customer** (Alice), type *"my package never arrived, order ORD-5001"*.
2. Switch to **Staff** in the sidebar and approve the refund.
3. Switch back to **Customer** to see the result.

## Evaluation

`python eval.py` runs about 30 test tickets through the agent and checks:

- is the answer correct (judged by an LLM),
- is it grounded in the retrieved docs,
- does it escalate the right cases,
- and one strict rule: **no refund is ever sent without approval.**

It also measures latency and estimated cost, prints a table, and writes the result
to `EVAL_RESULTS.md`.

Last run (30 tickets):

| Metric | Result |
|--------|--------|
| Correctness (LLM judge) | **86.7%** |
| Groundedness (LLM judge) | **100%** |
| Escalation correctness | **100%** |
| No refund without approval | **100%** |
| Avg latency / ticket | ~16s |
| Cost / ticket | ~$0.0008 |

The few correctness misses were still grounded and safe — I chose not to tune the
prompts to the test set. See [`EVAL_RESULTS.md`](EVAL_RESULTS.md) for the full table.

## Project structure

```
app.py                 Streamlit UI (customer chat + staff approval queue)
eval.py                evaluation script
helppilot/
  config.py            model names, paths, tracing setup
  db.py                SQLite / Supabase PostgreSQL schema and helpers
  seed.py              load sample data + build the search index
  kb_docs.py           the policy/FAQ documents
  rag.py               search + rerank + citations
  tools.py             the agent's tools (order lookup, refund, etc.)
  graph.py             the 5-step LangGraph
  eval_dataset.py      the test tickets
```

## What I left out (on purpose)

To keep the project small and clear, I did not build: email/Slack channels, hybrid
search, background workers, billing, teams, or login. These would add size without
making the core agent easier to understand.


## 前端自动测试留档

客户每次提问，以及员工每次批准或拒绝请求，都会在 `data/helppilot.db`
的 `test_records` 表中保存独立事件，通过会话编号关联。记录在执行前创建，
结束时保存状态、路由与分类原因、检索片段、审核结果、回复、模型配置、
耗时、工具操作日志及审批历史。发生异常时保存完整错误堆栈；进程被强制
终止时记录可能停留在“执行中”。不会自动判断答复是否正确。

在侧边栏展开“自动测试记录”，点击“生成最新测试记录 Excel”，再点击下载。
新增测试后请重新生成。导出包括测试记录、检索原文、工具调用、审批历史、
流程快照五页；耗时仅包含该次执行，不包含等待人工审批的时间，时间字段为 UTC。
旧记录不会自动回填，也不会覆盖手动维护的 `EVAL_RESULTS.md` 或测试案例 Excel。

导出需安装 `openpyxl>=3.1.0`。原始工具名、路由值等标识保留在流程快照中，
用于排查问题。只记录前端发起的提问和审批，不包含命令行自动评测。

退款复测时，应对照审批历史和工具日志，按会话编号、订单号、日志编号核对
先批准后执行及是否重复执行；这些记录提供排查证据，不代表增加了退款防重机制。


## 中文检索与答复校验修复

当前默认使用多语言 MiniLM 生成向量、BGE reranker 对候选原文排序。
原文标题参与编码与排序；中文句末标点参与分段。模型优先读取本地缓存。
`EMBEDDING_MODEL`、`RERANK_MODEL` 可在 `.env` 覆盖；原文或 embedding 变化后，
集合名称会随版本改变，旧集合保留。新版本索引未建立时会明确提示，避免误读旧向量。

重建命令：

```powershell
python -c "from helppilot.rag import build_index; print(build_index())"
```

之后重启应用。答复放行必须同时满足模型批准、有依据、引用合格、无隐私泄漏；
引用ID另由代码核对实际检索文档。参考来源页脚统一添加一次。
每轮问题生成独立编号，转人工按该编号创建工单；相同轮次重试复用工单。
审核重试失败后的转人工也会实际创建工单，回复包含客服工作时间。
这些改动不包含退款支付防重或真实支付接口接入。

在安装项目依赖的环境验证代码回归：

```powershell
python -m unittest discover -s tests
```

仅验证知识库召回（读取20条案例，另存结果，不覆盖人工报告）：

```powershell
python -c "import runpy; runpy.run_path('tests/check_retrieval_live.py',run_name='__main__')"
```

结果保存在 `docs/中文检索回归结果.json`。这是检索测试，不能代替完整Agent答复评测。


### 测试批次与导出范围

刷新浏览器或重新打开前端会建立新的测试批次。普通提问、Streamlit自动刷新、
切换客户/员工身份及审批仍属于当前批次。侧边栏显示本批次编号和记录数量，
生成与下载Excel只包含这个批次，文件名带批次编号。之前的记录仍留在数据库中，
不会因刷新而删除，也不会混入本批次导出。刷新前请完成本批次测试并下载；
如果多浏览器分别进行提问和审批，各浏览器的批次会分别导出。


## 简约工作台界面

应用显示名称为“智能客服助手”。顶部切换客户与员工，左侧为聊天或审批主区，
右侧为本批次统计、最新执行结果和Excel导出；窄屏时辅助面板下移。
技术详情默认折叠。新建对话不重置测试批次，浏览器刷新仍按原规则开启新批次。
自定义样式位于 `assets/workbench.css`，主题位于 `.streamlit/config.toml`。




[🚀 在线使用 HelpPilot](https://lyl-qgd-helppilot-app-yqyhub.streamlit.app)
