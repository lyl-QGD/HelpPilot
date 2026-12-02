"""Manual retrieval regression; no chat API calls or EVAL_RESULTS overwrite.
Run: python -m tests.check_retrieval_live is not required; execute this file from
project root with PYTHONPATH set, or use runpy as in the README.
"""
import json
from pathlib import Path
from openpyxl import load_workbook
from helppilot import config, rag
import torch

torch.set_num_threads(4)
workbook=load_workbook("docs/知识库与20条测试案例.xlsx",data_only=True)
results=[]
for row in list(workbook.worksheets[1].values)[3:]:
    case, category, kind, query = row[:4]
    docs=rag.retrieve(query)
    ids=[d["doc_id"] for d in docs]
    results.append({"案例":case,"问题":query,"预期文档":category if kind=="库内" else None,
                    "实际文档":ids,"前三召回":category in ids if kind=="库内" else None,
                    "原文":docs})
    print(case,ids,flush=True)
positive=[r for r in results if r["预期文档"]]
report={"embedding":config.EMBEDDING_MODEL,"reranker":config.RERANK_MODEL,
        "索引集合":rag._index_name(),"库内案例数":len(positive),
        "前三召回成功数":sum(r["前三召回"] for r in positive),
        "说明":"仅检查检索，不代表模型最终回答正确。库外问题无目标文档，不以返回候选片段判定编造。",
        "案例":results}
Path("docs/中文检索回归结果.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("Recall@3:",report["前三召回成功数"],"/",len(positive),flush=True)
