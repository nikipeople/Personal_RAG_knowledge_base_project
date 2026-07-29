"""
个人知识库 RAG 核心模块（FAISS + DashScope）。
五环节：load_documents → split_documents → build_index → search → generate_answer，
外加整合入口 rag_pipeline（带流水线步骤）。
"""
import os
import json
import time
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

from config import RAG_TOP_K
from document_cleaning import clean_document_pages

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(PROJECT_ROOT, "faiss_store")
META_PATH = os.path.join(INDEX_DIR, "meta.json")
MANIFEST_PATH = os.path.join(INDEX_DIR, "manifest.json")  # 增量索引清单：source -> {mtime, ids}


# ============================================================
# 1. 文档加载
# ============================================================
def load_documents(directory: str = "./knowledge", progress_callback=None):
    from langchain_community.document_loaders import TextLoader
    from langchain_core.documents import Document
    import glob

    from text_extract import extract_docx_bytes, extract_pdf_bytes

    documents = []

    pdf_dir = os.path.join(directory, "pdfs")
    if os.path.exists(pdf_dir):
        pdf_files = glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True)
        for i, f in enumerate(pdf_files):
            try:
                if progress_callback:
                    progress_callback(f"加载 PDF: {os.path.basename(f)}", 0.0)
                with open(f, "rb") as fp:
                    raw = fp.read()
                txt = extract_pdf_bytes(raw).strip()
                if txt:
                    documents.append(Document(page_content=txt, metadata={"source": f}))
                else:
                    print(f"[!] PDF 无文本（可能为扫描件）: {f}")
            except Exception as e:
                print(f"[!] PDF load failed {f}: {e}")

    text_dir = os.path.join(directory, "texts")
    if os.path.exists(text_dir):
        md_files = glob.glob(os.path.join(text_dir, "**/*.md"), recursive=True)
        txt_files = glob.glob(os.path.join(text_dir, "**/*.txt"), recursive=True)
        docx_files = glob.glob(os.path.join(text_dir, "**/*.docx"), recursive=True)
        all_text_files = md_files + txt_files
        n_txt = len(all_text_files)
        for i, f in enumerate(all_text_files):
            try:
                if progress_callback:
                    progress_callback(f"加载文本: {os.path.basename(f)}", 0.0)
                documents.extend(TextLoader(f, encoding="utf-8").load())
            except Exception as e:
                print(f"[!] Text load failed {f}: {e}")
        for i, f in enumerate(docx_files):
            try:
                if progress_callback:
                    progress_callback(f"加载 Word: {os.path.basename(f)}", 0.0)
                with open(f, "rb") as fp:
                    txt = extract_docx_bytes(fp.read()).strip()
                if txt:
                    documents.append(Document(page_content=txt, metadata={"source": f}))
            except Exception as e:
                print(f"[!] DOCX load failed {f}: {e}")

    if os.getenv("CLEAN_DOCUMENTS_ON_LOAD", "1").strip() not in ("0", "false", "False"):
        documents = clean_document_pages(documents)

    if progress_callback:
        progress_callback(f"已加载 {len(documents)} 个文档（含清洗）", 0.5)
    return documents


# ---------- 增量索引用助手 ----------
def _list_knowledge_files(directory: str):
    """扫描知识库目录，返回 [(绝对路径, mtime)]，与 load_documents 的扫描范围一致。"""
    import glob
    out = []
    pdf_dir = os.path.join(directory, "pdfs")
    if os.path.exists(pdf_dir):
        for f in glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True):
            out.append((os.path.abspath(f), os.path.getmtime(f)))
    text_dir = os.path.join(directory, "texts")
    if os.path.exists(text_dir):
        for pat in ("**/*.md", "**/*.txt", "**/*.docx"):
            for f in glob.glob(os.path.join(text_dir, pat), recursive=True):
                out.append((os.path.abspath(f), os.path.getmtime(f)))
    return out


def _load_files(file_paths, progress_callback=None):
    """加载给定文件列表（pdf/md/txt/docx），返回清洗后的 Document 列表。"""
    from langchain_community.document_loaders import TextLoader
    from langchain_core.documents import Document
    from text_extract import extract_docx_bytes, extract_pdf_bytes

    documents = []
    n = len(file_paths)
    for i, f in enumerate(file_paths):
        ext = os.path.splitext(f)[1].lower()
        try:
            if progress_callback:
                progress_callback(f"加载: {os.path.basename(f)}", 0.0)
            if ext == ".pdf":
                with open(f, "rb") as fp:
                    txt = extract_pdf_bytes(fp.read()).strip()
                if txt:
                    documents.append(Document(page_content=txt, metadata={"source": f}))
                else:
                    print(f"[!] PDF 无文本（可能为扫描件）: {f}")
            elif ext in (".md", ".txt", ".markdown"):
                documents.extend(TextLoader(f, encoding="utf-8").load())
            elif ext == ".docx":
                with open(f, "rb") as fp:
                    txt = extract_docx_bytes(fp.read()).strip()
                if txt:
                    documents.append(Document(page_content=txt, metadata={"source": f}))
        except Exception as e:
            print(f"[!] load failed {f}: {e}")

    if os.getenv("CLEAN_DOCUMENTS_ON_LOAD", "1").strip() not in ("0", "false", "False"):
        documents = clean_document_pages(documents)
    return documents


def _read_manifest():
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[!] manifest read failed: {e}")
    return {"files": {}}


def _write_manifest(manifest):
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


# ============================================================
# 2. 文档切片
# ============================================================
def split_documents(documents, chunk_size=500, chunk_overlap=50, progress_callback=None):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    if progress_callback:
        progress_callback("正在切分文档...", 0.0)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if progress_callback:
        progress_callback(f"已切分为 {len(chunks)} 个文本块", 0.0)
    return chunks


# ============================================================
# 3. 向量数据库 - FAISS（带磁盘缓存）
# ============================================================
_vectorstore = None


def reset_vectorstore_cache():
    global _vectorstore
    _vectorstore = None


def _get_embeddings():
    from langchain_community.embeddings import DashScopeEmbeddings
    return DashScopeEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-v3"),
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
    )


def _create_chat_model():
    """对话模型工厂：当前固定阿里通义（DashScope）。换嵌入模型须重建索引。"""
    from langchain_community.chat_models import ChatTongyi
    return ChatTongyi(
        model=os.getenv("MODEL_NAME", "qwen-turbo"),
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
    )


def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    if os.path.exists(INDEX_DIR) and os.path.exists(os.path.join(INDEX_DIR, "index.faiss")):
        try:
            _vectorstore = _load_faiss_ascii(INDEX_DIR, _get_embeddings())
            return _vectorstore
        except Exception as e:
            print(f"[!] cache load failed: {e}")
    return None


def _save_faiss_ascii(vectorstore, dir_path: str) -> None:
    """用 Python 文件 I/O + faiss serialize 落盘，绕开 faiss-cpu 在 Windows 上无法处理
    含中文路径的 C++ char* 问题。"""
    import faiss
    import pickle
    import numpy as np

    os.makedirs(dir_path, exist_ok=True)
    arr = faiss.serialize_index(vectorstore.index)  # numpy uint8 array
    with open(os.path.join(dir_path, "index.faiss"), "wb") as f:
        f.write(np.asarray(arr).tobytes())
    data = (vectorstore.docstore, vectorstore.index_to_docstore_id)
    with open(os.path.join(dir_path, "index.pkl"), "wb") as f:
        pickle.dump(data, f)


def _load_faiss_ascii(dir_path: str, embeddings):
    import faiss
    import pickle
    import numpy as np
    from langchain_community.vectorstores import FAISS

    with open(os.path.join(dir_path, "index.faiss"), "rb") as f:
        arr = np.frombuffer(f.read(), dtype=np.uint8)
    index = faiss.deserialize_index(arr)
    with open(os.path.join(dir_path, "index.pkl"), "rb") as f:
        docstore, index_to_docstore_id = pickle.load(f)
    return FAISS(embedding_function=embeddings, index=index,
                 docstore=docstore, index_to_docstore_id=index_to_docstore_id)


def _embed_from_chunks_batched(chunks, embeddings, progress_callback=None,
                              batch_size=40, max_retry=5):
    """分批 from_documents 建索引，每批之间回调进度（保活），网络错误自动重试。
    进度 pct = 已嵌入块/总块（0..1），文字为「索引更新进度：xx.xx%」。"""
    from langchain_community.vectorstores import FAISS
    vs = None
    n = len(chunks) or 1
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        for attempt in range(max_retry):
            try:
                if vs is None:
                    vs = FAISS.from_documents(batch, embeddings)
                else:
                    vs.add_documents(batch)
                break
            except Exception:
                if attempt == max_retry - 1:
                    raise
                time.sleep(2 ** (attempt + 1))  # 2,4,8,16,32s 指数退避
        if progress_callback:
            done = min(i + batch_size, len(chunks))
            pct = done / n
            progress_callback(f"索引更新进度：{pct * 100:.2f}%", pct)
    return vs


def _embed_add_chunks_batched(vs, chunks, embeddings, progress_callback=None,
                              batch_size=40, max_retry=5):
    """分批 add_documents 追加进现有索引，返回所有新 id；网络错误自动重试。
    进度 pct = 已嵌入块/总块（0..1），文字为「索引更新进度：xx.xx%」。"""
    all_ids = []
    n = len(chunks) or 1
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        for attempt in range(max_retry):
            try:
                ids = vs.add_documents(batch)
                all_ids.extend(ids)
                break
            except Exception:
                if attempt == max_retry - 1:
                    raise
                time.sleep(2 ** (attempt + 1))
        if progress_callback:
            done = min(i + batch_size, len(chunks))
            pct = done / n
            progress_callback(f"索引更新进度：{pct * 100:.2f}%", pct)
    return all_ids


def build_index(chunks, progress_callback=None):
    global _vectorstore

    if not chunks:
        raise ValueError("chunks 为空，无法构建索引。请先在 knowledge/ 下放置文档。")

    embeddings = _get_embeddings()

    if progress_callback:
        progress_callback("索引更新进度：0.00%", 0.0)

    t0 = time.time()
    _vectorstore = _embed_from_chunks_batched(chunks, embeddings, progress_callback)
    elapsed = time.time() - t0

    if progress_callback:
        progress_callback("索引更新进度：100.00%", 1.0)

    _save_faiss_ascii(_vectorstore, INDEX_DIR)

    # 构建 source -> ids 清单（用于后续增量 upsert）
    source_to_ids = {}
    for doc_id, doc in _vectorstore.docstore._dict.items():
        src = doc.metadata.get("source", "unknown")
        source_to_ids.setdefault(src, []).append(doc_id)
    manifest_files = {}
    for src, ids in source_to_ids.items():
        try:
            mtime = os.path.getmtime(src)
        except OSError:
            mtime = None
        manifest_files[src] = {"mtime": mtime, "ids": ids}
    _write_manifest({"files": manifest_files})

    meta = {
        "chunk_count": len(chunks),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-v3"),
        "build_time_sec": round(elapsed, 1),
        "knowledge_profile": "personal_knowledge_base",
        "llm_provider": os.getenv("LLM_PROVIDER", "aliyun"),
        "index_mode": "full",
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if progress_callback:
        progress_callback("索引已保存", 1.0)
    return meta


def incremental_update(knowledge_dir: str, progress_callback=None) -> dict:
    """增量 upsert：只对新/改文件重新嵌入并追加，对已删文件删除其向量。
    要求已有全量索引；嵌入模型变更时拒绝（须全量重建）。"""
    global _vectorstore

    vs = get_vectorstore()
    if vs is None:
        raise RuntimeError("尚无索引，请先点击「重建索引」做一次全量构建，再使用增量追加。")

    meta = get_index_meta() or {}
    cur_emb = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    if meta.get("embedding_model") and meta["embedding_model"] != cur_emb:
        raise RuntimeError(
            f"嵌入模型已变更（索引:{meta['embedding_model']} → 当前:{cur_emb}），"
            f"向量维度不兼容，请用「重建索引」全量重构。"
        )

    manifest = _read_manifest()
    files = _list_knowledge_files(knowledge_dir)
    file_map = {p: m for p, m in files}

    changed, deleted, unchanged = [], [], 0
    for path, mtime in files:
        rec = manifest.get("files", {}).get(path)
        if rec is None or rec.get("mtime") != mtime:
            changed.append(path)
        else:
            unchanged += 1
    for path in list(manifest.get("files", {}).keys()):
        if path not in file_map:
            deleted.append(path)

    if progress_callback:
        progress_callback(f"待新增/更新 {len(changed)}，待删除 {len(deleted)}，未变 {unchanged}", 0.1)

    # 删除：被改文件 + 被删文件的旧向量
    ids_to_delete = []
    for path in changed + deleted:
        rec = manifest.get("files", {}).get(path)
        if rec:
            ids_to_delete.extend(rec.get("ids", []))
    if ids_to_delete:
        try:
            vs.delete(ids_to_delete)
        except Exception as e:
            print(f"[!] delete old ids failed: {e}")

    # 加载 + 切片 + 追加：仅 changed
    added_chunks = 0
    new_ids_by_source = {}
    if changed:
        if progress_callback:
            progress_callback("加载新/改文件...", 0.0)
        docs = _load_files(changed, progress_callback)
        chunks = split_documents(docs, progress_callback=None)
        if chunks:
            if progress_callback:
                progress_callback("索引更新进度：0.00%", 0.0)
            t0 = time.time()
            ids = _embed_add_chunks_batched(
                vs, chunks, _get_embeddings(), progress_callback
            )
            added_chunks = len(chunks)
            for ch_id, ch in zip(ids, chunks):
                src = ch.metadata.get("source", "unknown")
                new_ids_by_source.setdefault(src, []).append(ch_id)
            if progress_callback:
                progress_callback("索引更新进度：100.00%", 1.0)

    # 重建 manifest：保留未变，更新 changed，丢弃 deleted
    new_manifest_files = {}
    for path, mtime in files:
        if path in new_ids_by_source:
            new_manifest_files[path] = {"mtime": mtime, "ids": new_ids_by_source[path]}
        elif path in manifest.get("files", {}):
            new_manifest_files[path] = manifest["files"][path]
    _write_manifest({"files": new_manifest_files})

    # 落盘向量库
    _save_faiss_ascii(vs, INDEX_DIR)

    # 更新 meta（保留原 built_at，只更新 last_updated_at）
    chunk_count = int(vs.index.ntotal) if hasattr(vs, "index") else 0
    meta2 = dict(meta)
    meta2["chunk_count"] = chunk_count
    meta2["last_updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta2["index_mode"] = "incremental"
    meta2["last_incremental"] = {
        "added_files": len(changed),
        "deleted_files": len(deleted),
        "unchanged_files": unchanged,
        "chunks_added": added_chunks,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta2, f, ensure_ascii=False, indent=2)

    if progress_callback:
        progress_callback("增量更新已保存", 1.0)

    return {
        "added_files": len(changed),
        "deleted_files": len(deleted),
        "unchanged_files": unchanged,
        "chunks_added": added_chunks,
        "chunk_count": chunk_count,
    }


def get_index_meta():
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_index_status(knowledge_dir: str = "./knowledge", recent_n: int = 5) -> dict:
    """汇总知识库状态：构建时间、最近更新时间、文件数、最近添加文件、全部文件名。"""
    meta = get_index_meta() or {}
    manifest = _read_manifest()
    # 全部知识库文件（磁盘实际存在）
    all_paths = [p for p, _m in _list_knowledge_files(knowledge_dir)]
    all_names = [os.path.basename(p) for p in all_paths]
    # 最近添加文件：按 manifest 中的 mtime 近到远排序
    mf = manifest.get("files", {})
    recent = sorted(
        ((p, rec.get("mtime")) for p, rec in mf.items() if rec.get("mtime") is not None),
        key=lambda x: x[1],
        reverse=True,
    )
    recent_names = [os.path.basename(p) for p, _t in recent[:recent_n]]
    return {
        "ok": meta.get("chunk_count", 0) > 0,
        "built_at": meta.get("built_at", "?"),
        "last_updated_at": meta.get("last_updated_at", meta.get("built_at", "?")),
        "file_count": len(all_names),
        "recent_files": recent_names,
        "all_files": all_names,
    }


def search(query: str, top_k: int = RAG_TOP_K) -> List[dict]:
    vectorstore = get_vectorstore()
    if vectorstore is None:
        return []
    results = vectorstore.similarity_search_with_score(query, k=top_k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": round(float(score), 4),
        }
        for doc, score in results
    ]


# ============================================================
# 4. RAG 回答生成
# ============================================================
def generate_answer(
    question: str,
    context_chunks: List[dict],
    chat_history: Optional[List[dict]] = None,
) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    context_text = ""
    for i, chunk in enumerate(context_chunks, 1):
        context_text += f"\n[source {i}] ({chunk['source']}):\n{chunk['content']}\n"

    history_block = ""
    if chat_history:
        lines = []
        for m in chat_history[-10:]:
            label = "用户" if m.get("role") == "user" else "助手"
            lines.append(f"{label}：{(m.get('content') or '')[:700]}")
        history_block = "【对话上文（仅用于理解指代与追问，事实必须以参考信息为准）】\n" + "\n".join(lines) + "\n\n"

    system_prompt = """你是个人知识库问答助手。请仅根据下方「参考信息」回答「当前用户问题」，不得编造未在参考中出现的内容。
若用户追问中出现「它、上面、刚才」等指代，可结合「对话上文」理解意图，但具体事实只能来自参考信息。
要求：
- 用清晰、自然的中文；适当分点说明。
- 在句末或关键结论处用 [1][2] 等形式标注参考来源编号。
- 若参考信息不足以回答，请直接说明「知识库中未找到相关说明」，不要猜测。"""

    llm = _create_chat_model()
    human_body = f"{history_block}参考信息：\n{context_text}\n\n当前用户问题：{question}"

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_body),
    ])
    return response.content


# ============================================================
# 5. 完整 RAG 流水线（带可视化步骤）
# ============================================================
def rag_pipeline(
    question: str,
    knowledge_dir: str = "./knowledge",
    chat_history: Optional[List[dict]] = None,
    return_steps: bool = True,
) -> dict:
    from pipeline_steps import create_step, STEP_TEMPLATES

    t0 = time.time()
    steps = []

    # Step 1: 查询分析
    s = time.time()
    keywords = _extract_keywords(question)
    steps.append(create_step(
        name=STEP_TEMPLATES["query_analysis"]["name"],
        status="done",
        detail=f"识别到关键词：{', '.join(keywords[:5])}" if keywords else "直接检索原问题",
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["query_analysis"]["icon"],
    ))

    # Step 2: 对话上下文
    s = time.time()
    retrieval_query = question
    has_history = False
    if chat_history:
        tail = chat_history[-4:]
        prefix = "\n".join(
            ("用户" if m.get("role") == "user" else "助手") + "：" + (m.get("content") or "")[:200]
            for m in tail
        )
        retrieval_query = f"{prefix}\n当前问：{question}"[:2000]
        has_history = True
    steps.append(create_step(
        name=STEP_TEMPLATES["history_context"]["name"],
        status="done",
        detail=f"使用最近 {len(chat_history)} 轮对话上下文增强检索" if has_history else "单轮问答，无需历史上下文",
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["history_context"]["icon"],
    ))

    # Step 3: 向量检索
    s = time.time()
    vectorstore = get_vectorstore()
    if vectorstore is None:
        steps[-1]["status"] = "error"
        steps[-1]["detail"] = "未找到索引，请先在侧栏点击「重建索引」"
        return {
            "error": "知识库尚未就绪，请在左侧侧栏点击「重建索引」后再提问。",
            "steps": steps,
            "elapsed_ms": round((time.time() - t0) * 1000),
        }

    search_results = search(retrieval_query)
    if search_results:
        top_score = search_results[0]["score"]
        detail = f"返回 Top-{len(search_results)} 结果，最高相关度: {top_score}"
    else:
        detail = "未找到相关内容"
    steps.append(create_step(
        name=STEP_TEMPLATES["vector_search"]["name"],
        status="done",
        detail=detail,
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["vector_search"]["icon"],
    ))

    # Step 4: 上下文组装
    s = time.time()
    context_chunks = search_results[:RAG_TOP_K]
    steps.append(create_step(
        name=STEP_TEMPLATES["context_merge"]["name"],
        status="done",
        detail=f"组装 {len(context_chunks)} 个参考片段（共 {sum(len(c['content']) for c in context_chunks)} 字符）",
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["context_merge"]["icon"],
    ))

    # Step 5: LLM 生成
    s = time.time()
    answer = generate_answer(question, context_chunks, chat_history=chat_history)
    steps.append(create_step(
        name=STEP_TEMPLATES["llm_generate"]["name"],
        status="done",
        detail=f"生成 {len(answer)} 字符的回答",
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["llm_generate"]["icon"],
    ))

    # Step 6: 结果格式化
    s = time.time()
    formatted_answer = _format_answer_with_citations(answer, context_chunks)
    steps.append(create_step(
        name=STEP_TEMPLATES["answer_format"]["name"],
        status="done",
        detail=f"添加 {len(context_chunks)} 个引用标注",
        time_ms=round((time.time() - s) * 1000),
        icon=STEP_TEMPLATES["answer_format"]["icon"],
    ))

    elapsed = round((time.time() - t0) * 1000)
    result = {
        "question": question,
        "answer": formatted_answer,
        "sources": context_chunks,
        "elapsed_ms": elapsed,
    }
    if return_steps:
        result["steps"] = steps
    return result


def _extract_keywords(text: str) -> List[str]:
    import re
    stop_words = {
        "的", "了", "吗", "呢", "啊", "是", "在", "我", "你", "他", "她", "它",
        "这", "那", "有", "和", "与", "或", "但", "如果", "可以", "怎么", "如何",
        "什么", "为什么", "请问", "能", "想", "要", "会", "不会", "没", "没有",
    }
    words = re.findall(r'[一-鿿]+|[a-zA-Z]+', text)
    keywords = [w for w in words if w not in stop_words and len(w) > 1]
    return keywords[:10]


def _format_answer_with_citations(answer: str, context_chunks: List[dict]) -> str:
    if "[" in answer and "]" in answer:
        return answer
    if context_chunks:
        sources = list(dict.fromkeys(c["source"].split("/")[-1] for c in context_chunks))
        if sources:
            answer += f"\n\n---\n*参考来源：{', '.join(sources)}*"
    return answer
