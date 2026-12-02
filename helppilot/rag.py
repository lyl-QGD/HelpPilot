"""中文知识库：多语言向量召回、重排序与带版本的持久化索引。"""
from __future__ import annotations
import hashlib
import json
import re
from . import config
from .kb_docs import KB_DOCS

_client = None
_collection = None
_reranker = None
_embed_fn = None


def _model_path(model: str) -> str:
    # Resolve a complete local snapshot first, avoiding unnecessary network HEAD
    # requests when users already downloaded the public model.
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError, HFValidationError
    if Path(model).is_dir():
        return model
    try:
        return snapshot_download(model, local_files_only=True)
    except (LocalEntryNotFoundError, HFValidationError):
        return model


def _get_embed_fn():
    global _embed_fn
    if _embed_fn is None:
        from sentence_transformers import SentenceTransformer
        _embed_fn = SentenceTransformer(_model_path(config.EMBEDDING_MODEL))
    return _embed_fn


def _embedding_texts(texts: list[str], query: bool) -> list[str]:
    prefix = ("query: " if query else "passage: ") if "multilingual-e5" in config.EMBEDDING_MODEL else ""
    return [prefix + text for text in texts]


def _embed(texts: list[str], query: bool = False):
    return _get_embed_fn().encode(_embedding_texts(texts, query), normalize_embeddings=True).tolist()


def _get_client():
    global _client
    if _client is None:
        import chromadb
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client


def _index_name() -> str:
    # A model or source change must never silently reuse incompatible vectors.
    payload = json.dumps(["zh-title-chunks-v2", config.EMBEDDING_MODEL, KB_DOCS], ensure_ascii=False, sort_keys=True)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{config.CHROMA_COLLECTION}_{fingerprint}"


def _get_collection():
    global _collection
    name = _index_name()
    if _collection is None or _collection.name != name:
        _collection = _get_client().get_or_create_collection(
            name=name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedding_model": config.EMBEDDING_MODEL},
        )
    return _collection


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(_model_path(config.RERANK_MODEL), device="cpu")
    return _reranker


def _chunk(text: str, max_chars: int = 350) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    # Chinese punctuation does not require trailing whitespace.
    sentences = re.split(r"(?<=[。！？；])|(?<=[.!?])\s+", text.strip())
    chunks, buf = [], ""
    for sentence in sentences:
        for offset in range(0, len(sentence), max_chars):
            part = sentence[offset:offset + max_chars]
            if buf and len(buf) + len(part) > max_chars:
                chunks.append(buf)
                buf = ""
            buf += part
    if buf:
        chunks.append(buf)
    return chunks


def build_index() -> int:
    """Build current version without deleting the previous model's collection."""
    ids, docs, metas, inputs = [], [], [], []
    for doc in KB_DOCS:
        for i, chunk in enumerate(_chunk(doc["text"])):
            ids.append(f"{doc['id']}::{i}")
            docs.append(chunk)
            metas.append({"doc_id": doc["id"], "title": doc["title"], "chunk": i})
            inputs.append(f"{doc['title']}：{chunk}")
    embeddings = _embed(inputs)
    _get_collection().upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    return len(ids)


def ensure_index() -> int:
    """Build the current knowledge index only when the current version is empty."""
    collection = _get_collection()
    if collection.count():
        return collection.count()
    return build_index()


def retrieve(query: str, k: int = 3, fetch_k: int = 8) -> list[dict]:
    if k <= 0:
        return []
    col = _get_collection()
    count = col.count()
    if not count:
        ensure_index()
        col = _get_collection()
        count = col.count()
    if not count:
        raise RuntimeError("知识库索引为空。请检查知识库文档和嵌入模型配置。")
    # The small policy library can be fully reranked; for larger libraries use
    # bounded vector recall. Keep the original text separate from title/prefix.
    candidates = count if count <= 32 else min(max(k, fetch_k), count)
    res = col.query(query_embeddings=_embed([query], query=True), n_results=candidates)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    if not docs:
        return []
    reranker = config.RERANK_MODEL.strip().lower()
    if reranker in {"", "none", "off", "false"}:
        # Preserve vector ordering for small deployments that cannot fit a second model.
        scores = list(range(len(docs), 0, -1))
    else:
        scores = _get_reranker().predict([(query, f"{m['title']}：{text}") for text, m in zip(docs, metas)])
    ranked = sorted(zip(scores, docs, metas), key=lambda item: float(item[0]), reverse=True)[:k]
    return [{"doc_id": meta["doc_id"], "title": meta["title"], "text": text, "score": round(float(score), 4)}
            for score, text, meta in ranked]


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "结账看到临时预授权冻结，通常多久解除？"
    for doc in retrieve(query):
        print(f"[{doc['doc_id']}] {doc['score']} {doc['text']}")
