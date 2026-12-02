"""Deterministic checks for model verdicts and citation presentation."""
import re

_REFERENCE = re.compile(r"\[([^\[\]\n]+)\]")
_REDACTIONS = {"邮箱已隐藏", "电话号码已隐藏", "银行卡号已隐藏"}


def normalize_review(verdict: dict, reply: str, retrieved: list[dict]) -> dict:
    result = dict(verdict)
    valid_ids = {doc["doc_id"] for doc in retrieved}
    refs = set(_REFERENCE.findall(reply)) - _REDACTIONS
    invalid = refs - valid_ids
    if invalid:
        result["citations_ok"] = False
    passed = (result.get("approved") is True and result.get("grounded") is True
              and result.get("citations_ok") is True and result.get("pii_found") is False)
    result["approved"] = passed
    if not passed:
        problems = []
        if result.get("grounded") is not True:
            problems.append("存在无依据结论或依据检查字段无效")
        if result.get("citations_ok") is not True:
            problems.append("引用未通过检查")
        if invalid:
            problems.append("引用不在本次检索结果中：" + "、".join(sorted(invalid)))
        if result.get("pii_found") is not False:
            problems.append("隐私检查未通过或字段无效")
        result["reason"] = "；".join(filter(None,[str(result.get("reason", "")), *problems])) or "审核未通过或批准字段无效"
    return result


def format_sources(reply: str, citations: list[str]) -> tuple[str, list[str]]:
    # Only remove dedicated footer lines, preserving citations in the body.
    lines = [line for line in reply.splitlines()
             if not re.match(r"^\s*(?:\*\*)?(?:参考来源|来源|Sources)\s*[:：]", line, re.I)]
    reply = "\n".join(lines).strip()
    cited = list(dict.fromkeys(c for c in citations if f"[{c}]" in reply))
    if cited:
        reply += "\n\n参考来源：" + "、".join(f"[{c}]" for c in cited)
    return reply, cited
