#!/usr/bin/env python3
"""Stage 3 — LangChain RAG: retrieval-augmented question answering over the
extracted documents. All local, no API keys.

- Embeddings: sentence-transformers/all-MiniLM-L6-v2 via LangChain
  HuggingFaceEmbeddings (PyTorch).
- Vector store: FAISS (LangChain), one chunk per document section.
- Answering: the retrieved chunks become the context for the same
  Hugging Face QA transformer used in stage 2 (extractive RAG).

Usage:
  python src/rag_query.py --build [--ocr output/ocr_text.json]
  python src/rag_query.py --ask "What drug was prescribed to Aarav Sharma?"
  python src/rag_query.py --ask "..." --top-k 3
"""
import argparse
import json
import os
import re
import sys

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "distilbert-base-cased-distilled-squad"
INDEX_DIR = "output/rag_index"


def load_documents(ocr_path):
    from langchain_core.documents import Document

    with open(ocr_path) as f:
        docs = json.load(f)
    return [
        Document(page_content=d["text"],
                 metadata={"doc_id": d["doc_id"], "doc_type": d["doc_type"]})
        for d in docs
    ]


def build_index(ocr_path, index_dir=INDEX_DIR):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = load_documents(ocr_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    print(f"split {len(documents)} docs into {len(chunks)} chunks")
    print(f"loading embeddings {EMBED_MODEL} ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(index_dir)
    print(f"saved FAISS index to {index_dir}")
    return store


def load_index(index_dir=INDEX_DIR):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )


DOC_ID_RE = re.compile(r"\b[A-Z]{2,4}-\d{3,4}(?:-\d{4})?\b")


def _lexical_override(question, store):
    """Hybrid retrieval: if the question names a document identifier
    (e.g. an invoice number INV-2026-0142 or a report number LAB-001) that
    appears verbatim in exactly one document, answer from that document.
    Pure embedding similarity cannot tell near-identical identifiers apart
    (INV-2026-0142 vs INV-2026-0143), so the lexical match wins; otherwise
    fall back to semantic retrieval."""
    candidates = DOC_ID_RE.findall(question)
    if not candidates:
        return None
    hits = set()
    for doc in store.docstore._dict.values():
        if any(c in doc.page_content for c in candidates):
            hits.add(doc.metadata.get("doc_id"))
    return hits.pop() if len(hits) == 1 else None


STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "how", "is",
    "are", "was", "were", "the", "a", "an", "of", "for", "to", "in", "on",
    "by", "with", "and", "or", "does", "do", "did", "be", "been", "it",
    "its", "this", "that",
}


def _keywords(question):
    words = re.findall(r"[a-z]+", question.lower())
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def _rerank(question, candidates):
    """Lexical re-rank: score each candidate chunk by how many of the
    question's content words appear in it (ties keep embedding order).
    Embedding similarity alone cannot tell near-identical documents apart
    (two lab reports for different patients); the question's own words can.
    Returns the single best candidate."""
    keys = _keywords(question)
    scored = []
    for rank, doc in enumerate(candidates):
        text = doc.page_content.lower()
        overlap = sum(1 for k in keys if k in text)
        scored.append((-overlap, rank, doc))
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2]


def answer(question, store, qa, top_k=4):
    # Hybrid retrieval, in order:
    #  1. lexical override — the question names a document identifier
    #     (invoice/report/form number) found verbatim in one document;
    #  2. embedding retrieval of the top `top_k` candidates, re-ranked by
    #     question-keyword overlap, answering from the single best chunk.
    # Answering from one document keeps the small QA model from mixing up
    # values that appear in several similar documents.
    override = _lexical_override(question, store)
    if override:
        docs = [d for d in store.docstore._dict.values()
                if d.metadata.get("doc_id") == override]
        context = "\n---\n".join(
            f"[{override}] {d.page_content}" for d in docs
        )
        sources = [override]
    else:
        candidates = store.similarity_search(question, k=top_k)
        best = _rerank(question, candidates)
        context = f"[{best.metadata['doc_id']}] {best.page_content}"
        sources = [best.metadata["doc_id"]]
    result = qa.ask(question, context)
    return {
        "question": question,
        "answer": result["answer"].strip(),
        "qa_score": round(float(result["score"]), 3),
        "sources": sources,
    }


def load_qa():
    from qa_model import LocalQA

    print(f"loading QA model {QA_MODEL} (PyTorch, CPU)...")
    return LocalQA(QA_MODEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="output/ocr_text.json")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--ask", default=None)
    ap.add_argument("--top-k", type=int, default=4,
                    help="embedding candidates retrieved before re-ranking")
    ap.add_argument("--index", default=INDEX_DIR)
    args = ap.parse_args()

    if args.build:
        build_index(args.ocr, args.index)

    if args.ask:
        if not os.path.isdir(args.index):
            print("index not found — building it first")
            build_index(args.ocr, args.index)
        store = load_index(args.index)
        qa = load_qa()
        result = answer(args.ask, store, qa, top_k=args.top_k)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
