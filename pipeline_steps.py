"""RAG 流水线可视化执行步骤组件：在界面上展示每一步的执行过程和耗时。"""
import html
from typing import List, Dict, Optional

import streamlit as st


def create_step(name: str, status: str = "done", detail: str = "",
                time_ms: Optional[int] = None, icon: str = "⚙️") -> Dict:
    return {"name": name, "status": status, "detail": detail, "time_ms": time_ms, "icon": icon}


STEP_TEMPLATES = {
    "query_analysis": {"name": "查询分析", "icon": "🔍", "detail": "分析用户意图，提取关键词"},
    "history_context": {"name": "对话上下文", "icon": "💬", "detail": "结合历史对话增强检索"},
    "vector_search": {"name": "向量检索", "icon": "🎯", "detail": "在 FAISS 索引中匹配相关文档"},
    "context_merge": {"name": "上下文组装", "icon": "📝", "detail": "整合检索结果，构建 Prompt"},
    "llm_generate": {"name": "LLM 生成", "icon": "🤖", "detail": "调用大模型生成回答"},
    "answer_format": {"name": "结果格式化", "icon": "📋", "detail": "添加引用标注和来源信息"},
}


def render_pipeline_steps(steps: List[Dict], total_time_ms: int) -> None:
    if not steps:
        return

    completed = sum(1 for s in steps if s["status"] == "done")
    errors = sum(1 for s in steps if s["status"] == "error")

    step_items = []
    for i, step in enumerate(steps):
        status = step.get("status", "done")
        name = step.get("name", f"步骤 {i + 1}")
        detail = step.get("detail", "")
        time_ms = step.get("time_ms")
        icon = step.get("icon", "⚙️")

        if status == "done":
            status_color, status_icon, status_class = "#10b981", "✓", "step-done"
        elif status == "running":
            status_color, status_icon, status_class = "#3b82f6", "⟳", "step-running"
        else:
            status_color, status_icon, status_class = "#ef4444", "✗", "step-error"

        time_html = ""
        if time_ms is not None:
            time_text = f"{time_ms / 1000:.1f}s" if time_ms >= 1000 else f"{time_ms}ms"
            time_html = f'<span class="step-time">{time_text}</span>'

        detail_html = ""
        if detail:
            if len(detail) > 200:
                detail = detail[:200] + "..."
            detail_html = f'<div class="step-detail">{html.escape(detail)}</div>'

        step_items.append(f"""
<div class="step-item {status_class}">
  <div class="step-indicator">
    <span class="step-icon">{icon}</span>
    <span class="step-status-badge" style="background:{status_color}">{status_icon}</span>
  </div>
  <div class="step-content">
    <div class="step-header">
      <span class="step-name">{html.escape(name)}</span>
      {time_html}
    </div>
    {detail_html}
  </div>
</div>
""")

    steps_html = "\n".join(step_items)
    time_color = "#10b981" if total_time_ms < 3000 else "#f59e0b" if total_time_ms < 5000 else "#ef4444"

    if errors > 0:
        summary_text, summary_color = f"完成 {completed}/{len(steps)} 步 · {errors} 步失败", "#ef4444"
    else:
        summary_text, summary_color = f"✓ 全部 {len(steps)} 步完成", "#10b981"

    full_html = f"""
<style>
.pipeline-steps {{ background: linear-gradient(145deg,#ffffff 0%,#fafcff 100%); border:1px solid #e8ecf2;
  border-radius:14px; padding:1rem; margin:0.5rem 0 1rem 0; box-shadow:0 2px 8px rgba(15,23,42,0.04); }}
.pipeline-steps-header {{ display:flex; align-items:center; justify-content:space-between;
  margin-bottom:0.75rem; padding-bottom:0.5rem; border-bottom:1px solid #e8ecf2; }}
.pipeline-steps-title {{ font-size:0.85rem; font-weight:700; color:#334155; display:flex; align-items:center; gap:0.4rem; }}
.pipeline-steps-summary {{ font-size:0.75rem; font-weight:600; color:{summary_color}; }}
.pipeline-steps-time {{ font-size:0.72rem; color:{time_color}; font-weight:600;
  padding:0.25rem 0.6rem; background:{time_color}15; border-radius:6px; }}
.step-item {{ display:flex; gap:0.75rem; padding:0.6rem 0; border-bottom:1px solid #f1f5f9; }}
.step-item:last-child {{ border-bottom:none; }}
.step-indicator {{ position:relative; display:flex; flex-direction:column; align-items:center; flex-shrink:0; width:32px; }}
.step-icon {{ font-size:1rem; }}
.step-status-badge {{ position:absolute; top:-4px; right:-4px; width:14px; height:14px; border-radius:50%;
  color:white; font-size:0.6rem; display:flex; align-items:center; justify-content:center; font-weight:700; }}
.step-content {{ flex:1; min-width:0; }}
.step-header {{ display:flex; align-items:center; justify-content:space-between; gap:0.5rem; }}
.step-name {{ font-size:0.85rem; font-weight:600; color:#1e293b; }}
.step-time {{ font-size:0.7rem; color:#64748b; font-weight:500; background:#f1f5f9;
  padding:0.15rem 0.45rem; border-radius:4px; flex-shrink:0; }}
.step-detail {{ font-size:0.75rem; color:#64748b; margin-top:0.3rem; line-height:1.5; word-break:break-word; }}
.step-error .step-name {{ color:#dc2626; }}
.step-error .step-detail {{ color:#dc2626; background:#fef2f2; padding:0.4rem; border-radius:6px; }}
.step-item:not(:last-child) .step-indicator::after {{ content:''; position:absolute; top:24px; left:50%;
  transform:translateX(-50%); width:2px; height:calc(100% - 12px);
  background:linear-gradient(180deg,#e2e8f0 0%,#f1f5f9 100%); }}
.step-done .step-indicator::after {{ background:linear-gradient(180deg,#10b981 0%,#d1fae5 100%); }}
</style>
<div class="pipeline-steps">
  <div class="pipeline-steps-header">
    <span class="pipeline-steps-title"><span>🔄</span> 执行流程</span>
    <span class="pipeline-steps-summary">{summary_text}</span>
    <span class="pipeline-steps-time">总耗时 {total_time_ms}ms</span>
  </div>
  {steps_html}
</div>
"""
    st.markdown(full_html, unsafe_allow_html=True)
