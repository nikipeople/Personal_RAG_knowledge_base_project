"""
个人知识库问答助手 — Streamlit 入口
聊天界面 + 侧栏重建索引 + 流水线步骤可视化 + 来源引用 + 文档上传。
无登录 / 无多租户 / 无生产部署。
"""
from __future__ import annotations

import html
import os
import re
import glob

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import KB_BRAND_NAME, KB_SCENE_DESC, KB_SIMPLE_DESC, PAGE_ICON, PAGE_TITLE
from rag_core import (
    build_index,
    get_index_meta,
    get_index_status,
    incremental_update,
    load_documents,
    rag_pipeline,
    reset_vectorstore_cache,
    split_documents,
)
from pipeline_steps import render_pipeline_steps
from upload_handler import persist_uploaded_document

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(PROJECT_ROOT, "knowledge")
UPLOAD_DIR = os.path.join(KNOWLEDGE_DIR, "texts", "uploads")

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# 精简主题注入
st.markdown(
    """
<style>
.ek-hero { text-align:center; padding:2rem 0 1rem 0; }
.ek-hero h2 { margin:0 0 0.4rem 0; font-weight:700; letter-spacing:-0.02em; }
.ek-hero p { margin:0; color:#6b7280; }
.ek-section-title { font-size:0.9rem; font-weight:600; color:#475569; }
/* 重复名弹窗：网页正中心 */
.ek-modal-overlay { position:fixed; inset:0; background:rgba(15,23,42,0.45);
  display:flex; align-items:center; justify-content:center; z-index:9999; pointer-events:none; }
.ek-modal-card { background:#fff; border-radius:14px; padding:1.6rem 1.8rem;
  max-width:420px; width:86%; box-shadow:0 12px 40px rgba(15,23,42,0.25);
  text-align:center; font-family:inherit; pointer-events:auto; }
.ek-modal-card h3 { margin:0 0 0.8rem 0; font-size:1.05rem; color:#1e293b; }
.ek-modal-card p { margin:0 0 0.4rem 0; font-size:0.9rem; color:#475569; line-height:1.6; }
.ek-modal-card .ek-sim { font-weight:700; color:#b45309; }
.ek-modal-actions { display:flex; gap:0.7rem; margin-top:1rem; justify-content:center; }
.ek-btn { flex:1; display:inline-block; padding:0.5rem 0.8rem; border-radius:8px;
  text-decoration:none; text-align:center; font-size:0.88rem; font-weight:600;
  cursor:pointer; border:1px solid transparent; }
.ek-btn-secondary { background:#f1f5f9; color:#475569; border-color:#e2e8f0; }
.ek-btn-primary { background:#2563eb; color:#fff; }
/* 知识库状态徽章：紧凑，贴合文字 */
.ek-status-badge { display:inline-block; background:#dcfce7; color:#166534;
  font-size:0.8rem; font-weight:600; padding:0.12rem 0.55rem; border-radius:6px;
  line-height:1.4; }
.ek-status-badge.ek-status-warn { background:#fef3c7; color:#92400e; }
/* 侧栏次要按钮紧凑化（适配删除 ✕ 等小按钮文字高度） */
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  padding:0.22rem 0.55rem !important; font-size:0.82rem !important;
  min-height:0 !important; line-height:1.3 !important;
}
/* 上传器：隐藏「200MB per file • PDF, DOCX, MD, TXT,…」提示 */
[data-testid="stFileUploaderDropzoneInstructions"] { display:none !important; }
/* 去掉上传器的大白框，只保留里面的灰色按钮 */
[data-testid="stFileUploader"] {
  background:transparent !important; border:none !important;
  box-shadow:none !important;
}
[data-testid="stFileUploaderDropzone"] {
  background:transparent !important; border:none !important;
  box-shadow:none !important;
}
/* 上传按钮：隐藏原「Upload」文字（保留图标），注入「上传文件」。
   用 :has() 只命中「含文字标签」的浏览按钮，避免命中选中文件后的「移除(x)」图标按钮。 */
[data-testid="stFileUploaderDropzone"] button:has([data-testid="stMarkdownContainer"]) [data-testid="stMarkdownContainer"] { display:none !important; }
[data-testid="stFileUploaderDropzone"] button:has([data-testid="stMarkdownContainer"])::after {
  content:"上传文件" !important; font-size:0.85rem !important; font-weight:600 !important;
  white-space:nowrap !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []
if "dup_alert" not in st.session_state:
    st.session_state.dup_alert = None
if "pending_upload" not in st.session_state:
    st.session_state.pending_upload = None
if "pending_files" not in st.session_state:
    st.session_state.pending_files = []
if "up_key" not in st.session_state:
    st.session_state.up_key = 0
if "pending_dup_name" not in st.session_state:
    st.session_state.pending_dup_name = None
if "upload_error" not in st.session_state:
    st.session_state.upload_error = ""
if "has_new_import" not in st.session_state:
    st.session_state.has_new_import = False


def _strip_ts_prefix(stem: str) -> str:
    """剥离文件名前自动加的时间戳前缀，如 `20260729_155549_xxx` -> `xxx`。"""
    return re.sub(r"^\d{8}_\d{6}_", "", stem)


def _find_similar_stem(uploaded_name: str, knowledge_dir: str, threshold: float = 0.85):
    """比对上传文件名（去扩展名、去时间戳前缀）与知识库现有文件名（同样规整），
    返回最相似的现有文件名（去尾缀、去时间戳前缀）或 None。"""
    import difflib
    up_stem = _strip_ts_prefix(os.path.splitext(uploaded_name)[0].strip().lower())
    if not up_stem:
        return None
    existing_stems = []
    for pat in ("**/*.md", "**/*.txt", "**/*.pdf", "**/*.docx", "**/*.markdown"):
        for f in glob.glob(os.path.join(knowledge_dir, pat), recursive=True):
            raw = os.path.splitext(os.path.basename(f))[0]
            existing_stems.append(_strip_ts_prefix(raw))
    best, best_ratio = None, 0.0
    for stem in existing_stems:
        r = difflib.SequenceMatcher(None, up_stem, stem.strip().lower()).ratio()
        if r > best_ratio:
            best_ratio, best = r, stem
    return best if best_ratio >= threshold else None


# ============================================================
# 侧栏
# ============================================================
def render_sidebar() -> None:
    meta = get_index_meta()
    files = (
        glob.glob(os.path.join(KNOWLEDGE_DIR, "**/*.md"), recursive=True)
        + glob.glob(os.path.join(KNOWLEDGE_DIR, "**/*.txt"), recursive=True)
        + glob.glob(os.path.join(KNOWLEDGE_DIR, "**/*.pdf"), recursive=True)
        + glob.glob(os.path.join(KNOWLEDGE_DIR, "**/*.docx"), recursive=True)
    )

    with st.sidebar:
        st.markdown(
            f"""
<div style="display:flex;align-items:center;gap:10px;margin-bottom:0.3rem;">
  <span style="font-size:1.6rem;">📚</span>
  <div>
    <p style="margin:0;font-weight:700;font-size:1.05rem;">{html.escape(KB_BRAND_NAME)}</p>
    <p style="margin:0;font-size:0.78rem;color:#64748b;">个人知识库问答助手</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.divider()

        # 清空当前对话（移到个人知识库下方）
        if st.button("🗑 清空当前对话", use_container_width=True, key="btn_clear"):
            st.session_state.messages = []
            st.rerun()

        # 文档管理
        st.markdown("**文档管理**")

        # 1) 待导入清单（可逐个移除）
        for i, pf in enumerate(list(st.session_state.pending_files)):
            cols = st.columns([0.82, 0.18])
            size_kb = pf["size"] / 1024
            size_str = f"{size_kb:.1f}KB" if size_kb < 1024 else f"{size_kb/1024:.1f}MB"
            cols[0].caption(f"📄 {pf['name']} ({size_str})")
            if cols[1].button("✕", key=f"rm_pending_{i}", use_container_width=True):
                st.session_state.pending_files.pop(i)
                st.rerun()

        # 2) 上传器（+）放在清单下方，方便继续追加
        up = st.file_uploader(
            "上传文件",
            type=["pdf", "docx", "md", "txt", "markdown"],
            label_visibility="collapsed",
            accept_multiple_files=True,
            key=f"file_uploader_{st.session_state.up_key}",
        )
        st.caption("请上传pdf、word、markdown、txt文件。")
        # 持久化上传错误（跨 rerun 保留，避免一闪而过）
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)

        # 处理新选中文件：追加到待导入列表，不覆盖；并做批次校验
        if up is not None and len(up) > 0:
            new_files = up if isinstance(up, list) else [up]
            if len(new_files) > 5:
                # 超过5个：保留选择以便用户删减，仅持久化错误，不清空上传器
                st.session_state.upload_error = "一批次最多五个文件"
                st.rerun()
            else:
                oversized = [f.name for f in new_files if f.size > 10 * 1024 * 1024]
                if oversized:
                    st.session_state.upload_error = "单个上传文档最大10M，如需解析，请删除超过限额文档；"
                    st.rerun()
                else:
                    st.session_state.upload_error = ""
                    existing = {pf["name"] for pf in st.session_state.pending_files}
                    for f in new_files:
                        if f.name not in existing:
                            st.session_state.pending_files.append(
                                {"name": f.name, "data": f.getvalue(), "size": f.size}
                            )
                    # 接受才清空上传器，避免下次渲染时重复追加
                    st.session_state.up_key += 1
                    st.rerun()

        # 3) 导入并清洗：逐个查重，非重复的直接导入；首个重复触发弹窗
        if st.session_state.pending_files and st.button(
            "导入并清洗", use_container_width=True, key="btn_import"
        ):
            imported = 0
            dup_found = None  # (similar_name, pending_filename)
            remaining = []
            for pf in st.session_state.pending_files:
                similar = _find_similar_stem(pf["name"], KNOWLEDGE_DIR)
                if similar:
                    if dup_found is None:
                        dup_found = (similar, pf["name"])
                    remaining.append(pf)  # 重复项暂留，交由弹窗处理
                else:
                    try:
                        persist_uploaded_document(pf["data"], pf["name"], UPLOAD_DIR)
                        reset_vectorstore_cache()
                        imported += 1
                    except Exception as e:
                        st.error(f"导入失败 {pf['name']}：{e}")
                        remaining.append(pf)
            st.session_state.pending_files = remaining
            if imported:
                st.session_state.has_new_import = True
                st.success(f"已保存 {imported} 个文件，请重建索引后生效。")
            if dup_found:
                st.session_state.dup_alert = dup_found[0]
                st.session_state.pending_dup_name = dup_found[1]
                st.rerun()

        if st.button("重建索引（全量）", type="primary", use_container_width=True, key="btn_reindex"):
            if not st.session_state.has_new_import:
                st.warning("请上传文件")
            else:
                bar = st.progress(0)
                tx = st.empty()

                def _pg(m, p):
                    bar.progress(min(int(p * 100), 100))
                    tx.text(m)

                try:
                    with st.spinner("全量构建中…"):
                        _pg("扫描…", 0)
                        docs = load_documents(KNOWLEDGE_DIR, progress_callback=_pg)
                        if not docs:
                            st.warning("未找到可加载文档，请检查 knowledge/texts/ 或 knowledge/pdfs/。")
                        else:
                            ch = split_documents(docs, progress_callback=_pg)
                            build_index(ch, progress_callback=_pg)
                            st.session_state.has_new_import = False
                            st.success(f"全量完成，{len(ch)} 段。")
                            st.rerun()
                except Exception as e:
                    st.error("重建索引失败，请重试。")
                    with st.expander("详细错误（调试用）"):
                        st.code(f"{type(e).__name__}: {e}")

        if st.button("仅追加新文档（增量）", use_container_width=True, key="btn_incremental"):
            if not st.session_state.has_new_import:
                st.warning("请上传文件")
            else:
                bar = st.progress(0)
                tx = st.empty()

                def _pg2(m, p):
                    bar.progress(min(int(p * 100), 100))
                    tx.text(m)

                try:
                    with st.spinner("增量更新中…"):
                        summary = incremental_update(KNOWLEDGE_DIR, progress_callback=_pg2)
                    st.session_state.has_new_import = False
                    st.success(
                        f"增量完成：新增/更新 {summary['added_files']} 个文件，"
                        f"删除 {summary['deleted_files']} 个，"
                        f"新增 {summary['chunks_added']} 段，索引共 {summary['chunk_count']} 段。"
                    )
                    st.rerun()
                except Exception as e:
                    st.error("重建索引失败，请重试。")
                    with st.expander("详细错误（调试用）"):
                        st.code(f"{type(e).__name__}: {e}")

        st.divider()

        # 知识库状态（可展开/收起，点击标题切换）
        status = get_index_status(KNOWLEDGE_DIR)
        with st.expander("知识库状态", expanded=True):
            if status["ok"]:
                st.markdown('<span class="ek-status-badge">索引正常</span>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<span class="ek-status-badge ek-status-warn">尚未构建</span>',
                            unsafe_allow_html=True)
            st.caption(f"构建于 {status['built_at']}")
            st.caption(f"最近更新时间：{status['last_updated_at']}")
            with st.expander("最近添加文件名称"):
                if status["recent_files"]:
                    for name in status["recent_files"]:
                        st.caption(name)
                else:
                    st.caption("无")
            with st.expander(f"知识库文件 {status['file_count']} 个"):
                if status["all_files"]:
                    for name in status["all_files"]:
                        st.caption(name)
                else:
                    st.caption("无")


render_sidebar()

# 重复名弹窗（原生 st.dialog，按钮为真正的 Streamlit widget，无导航/新窗口）
@st.dialog("⚠️ 文档名称疑似重复")
def _dup_dialog():
    similar = st.session_state.dup_alert
    st.markdown("该上传文档疑似存在于知识库中，")
    st.markdown(f"相似名称为【<span style='color:#b45309;font-weight:700'>{html.escape(similar)}</span>】",
                unsafe_allow_html=True)
    st.caption("请确认是否仍要导入。")
    col1, col2 = st.columns(2)
    if col1.button("知道了（不导入）", use_container_width=True, key="btn_dup_dismiss"):
        name = st.session_state.get("pending_dup_name")
        if name:
            st.session_state.pending_files = [
                pf for pf in st.session_state.pending_files if pf["name"] != name
            ]
        st.session_state.dup_alert = None
        st.session_state.pending_dup_name = None
        st.rerun()
    if col2.button("仍然导入", use_container_width=True, key="btn_dup_force"):
        name = st.session_state.get("pending_dup_name")
        if name:
            pf = next((p for p in st.session_state.pending_files if p["name"] == name), None)
            if pf:
                try:
                    persist_uploaded_document(pf["data"], pf["name"], UPLOAD_DIR)
                    reset_vectorstore_cache()
                    st.session_state.has_new_import = True
                except Exception as e:
                    st.error(f"导入失败：{e}")
            st.session_state.pending_files = [
                p for p in st.session_state.pending_files if p["name"] != name
            ]
        st.session_state.dup_alert = None
        st.session_state.pending_dup_name = None
        st.rerun()


if st.session_state.dup_alert:
    _dup_dialog()

# ============================================================
# 主区
# ============================================================
meta_main = get_index_meta()
_idx_ok = meta_main is not None and meta_main.get("chunk_count", 0) > 0

st.markdown(
    f"""
<div class="ek-hero">
  <div style="font-size:2.2rem;margin-bottom:0.5rem;">💬</div>
  <h2>你好，我是{html.escape(KB_BRAND_NAME)}问答助手</h2>
  <p>{html.escape(KB_SIMPLE_DESC)}</p>
</div>
""",
    unsafe_allow_html=True,
)

if not _idx_ok:
    st.warning("知识库尚未就绪，请在左侧侧栏点击「重建索引」后再提问。")

example_questions = [
    ("📖", "深度工作的四条规则是什么？"),
    ("🧠", "RAG 的典型流程有哪几步？"),
    ("⏰", "番茄工作法是怎么安排的？"),
    ("🗂️", "个人知识库项目用了哪些技术？"),
]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_text = st.session_state.messages[-1]["content"]
    history = st.session_state.messages[:-1]

    with st.chat_message("assistant"):
        with st.spinner("正在检索知识库并生成回答…"):
            try:
                result = rag_pipeline(user_text, knowledge_dir=KNOWLEDGE_DIR, chat_history=history)
            except Exception as e:
                import traceback
                st.error(f"运行异常：{e}")
                st.code(traceback.format_exc())
                response_text = f"系统错误：{e}"
                st.session_state.messages.append({"role": "assistant", "content": response_text})
                st.stop()

        if "error" in result:
            st.error(result["error"])
            response_text = result["error"]
        else:
            if "steps" in result:
                render_pipeline_steps(result["steps"], result["elapsed_ms"])

            st.markdown(result["answer"])
            response_text = result["answer"]

            with st.expander(f"📎 参考来源 · {len(result['sources'])} 条"):
                for i, src in enumerate(result["sources"], 1):
                    preview = src["content"][:500] + ("…" if len(src["content"]) > 500 else "")
                    st.markdown(f"**[{i}]** `{os.path.basename(src['source'])}` · `{src['score']}`\n\n> {preview}")
                    st.divider()

            st.caption(f"⏱ 总耗时 {result['elapsed_ms']} ms")

    st.session_state.messages.append({"role": "assistant", "content": response_text})

if prompt := st.chat_input("输入问题，支持连续追问…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

if not st.session_state.messages:
    st.markdown('<p class="ek-section-title" style="text-align:center;">试试问我</p>',
                unsafe_allow_html=True)
    cols = st.columns(len(example_questions))
    for col, (icon, q) in zip(cols, example_questions):
        if col.button(f"{icon}  {q}", key=f"ex_{q}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()
