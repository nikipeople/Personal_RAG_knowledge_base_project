# 个人知识库 · RAG 智能问答

> 把你的笔记、读书摘录、学习资料扔进去，AI 自动从你的知识库里找答案——支持 PDF / Word / Markdown / TXT，带引用、带流水线可视化，本地一键跑起。

[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=flat)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Facebook-blue?style=flat)](https://faiss.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?style=flat&logo=streamlit)](https://streamlit.io)
[![DashScope](https://img.shields.io/badge/DashScope-阿里云-615CED?style=flat)](https://dashscope.aliyun.com)

---
<img width="1911" height="850" alt="image" src="https://github.com/user-attachments/assets/6ea05448-daf4-4ccb-a3d5-c0450ab9272e" />

## 目录

- [它是什么](#它是什么)
- [核心功能](#核心功能)
- [快速开始](#快速开始)
- [使用流程](#使用流程)
- [技术架构](#技术架构)
- [技术难点](#技术难点)
- [命令行工具](#命令行工具)

---

## 它是什么

一个**本地运行的 RAG（检索增强生成）个人知识库问答助手**，帮你做三件事：

1. **导入文档**：PDF / Word / Markdown / TXT，上传后自动抽取正文并清洗
2. **智能问答**：问它任何问题，AI 先从你的文档里检索相关片段，再基于片段回答
3. **查看来源**：每条回答都标注参考文档与置信度，并展示 RAG 流水线每一步的执行状态

不需要训练模型，不需要 GPU，配一个 DashScope API Key 即可。

---

## 核心功能

| 你能做什么 | 说明 |
|-----------|------|
| **多格式文档** | PDF（PyMuPDF/pypdf）、Word（python-docx）、Markdown、TXT 自动加载与清洗 |
| **批量上传 + 追加** | 一次性多选文件，追加进待导入清单而非覆盖；单批最多 5 个、单文件最大 10MB |
| **重复名检测** | 导入前比对文件名（自动剥离时间戳前缀），疑似重复弹窗确认「不导入 / 仍然导入」 |
| **智能切片** | RecursiveCharacterTextSplitter，500 字符/块、50 重叠，保留上下文 |
| **向量检索** | FAISS 语义搜索，Top-K 命中相关片段 |
| **引用标注** | 每条回答标注参考文档与相似度 |
| **可视化流水线** | 实时展示 RAG 每步执行状态与耗时 |
| **全量 + 增量索引** | 全量重建重算所有文档；增量只对新增/修改文件嵌入，未变的跳过 |
| **索引持久化** | 首次构建后落盘到 `faiss_store/`，后续秒级加载 |
| **知识库状态面板** | 索引正常 / 构建时间 / 最近更新时间 / 最近添加文件 / 全部文件清单，均可展开收起 |

---

## 快速开始

```bash
# 1. 安装依赖（建议用虚拟环境）
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. 配置 API Key
copy .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
# 获取地址：https://dashscope.console.aliyun.com/

# 3. 启动
streamlit run app.py
```

浏览器自动打开 `http://localhost:9527`，即可体验。

> 端口默认 9527（见 `.streamlit/config.toml`），如需修改改该文件即可。

---

## 使用流程

1. **放入文档**：两种方式任选
   - 直接把文件放进 `knowledge/texts/`（MD/TXT）或 `knowledge/pdfs/`（PDF）
   - 或在网页侧栏「文档管理」点「上传文件」批量选择 → 「导入并清洗」保存到 `knowledge/texts/uploads/`
2. **构建索引**：点侧栏「重建索引（全量）」或「仅追加新文档（增量）」
   - 没上传新文件时点这两个按钮会提示「请上传文件」
   - 构建时显示「索引更新进度：xx.xx%」进度条
3. **开始问答**：在聊天框输入问题，系统自动检索 + 生成带引用的回答
4. **查看来源**：展开「参考来源」查看检索到的原文片段

> 重复文件名会在导入前弹窗拦截：疑似重复时可选「知道了（不导入）」或「仍然导入」（覆盖同名）。

---

## 技术架构

```
用户提问 → 关键词分析 → 向量检索(FAISS) → 获取 Top-K 片段 → LLM 生成回答(带引用)
                                                              ↓
                                  文档加载 → 清洗 → 切片 → 嵌入(DashScope) → FAISS 落盘
```

| 模块 | 技术 | 说明 |
|------|------|------|
| 文档加载 | PyMuPDF / pypdf / python-docx / TextLoader | PDF/Word/MD/TXT 多格式 |
| 文本清洗 | `document_cleaning.py` | 去多余空白、规整标点 |
| 文本切片 | RecursiveCharacterTextSplitter | 500 字符/块，50 重叠 |
| 向量化 | DashScope Embeddings（`text-embedding-v3`） | 语义向量 |
| 向量存储 | FAISS + 自定义 ASCII 落盘 | 本地持久化，绕开 Windows 中文路径问题 |
| LLM | DashScope Chat（`qwen-turbo`） | 回答生成 |
| 前端 UI | Streamlit Chat + 侧栏 | 聊天 / 文档管理 / 知识库状态 |

### 可视化执行步骤

每次问答都会展示 RAG 流水线的完整执行过程：

```
🔄 执行流程                          ✓ 全部 6 步完成          总耗时 3200ms
🔍 查询分析                          2ms      识别到关键词：如何, 退货, 申请
🎯 向量检索                          450ms    命中已有索引 → 返回 Top-4 结果
🤖 LLM 生成                          2800ms   生成带引用的回答
```

---

## 技术难点

### 1. FAISS 在 Windows 中文路径下无法写盘
`faiss.write_index` 用 C++ `char*` 路径，遇到含中文的目录（如 `RAG智能项目个人知识库问答`）会报 `could not open ... for writing`。改用 `faiss.serialize_index` 序列化为 numpy 字节数组，再用 Python `open()` 写盘，绕开了该限制（见 `rag_core.py` 的 `_save_faiss_ascii` / `_load_faiss_ascii`）。

### 2. 增量索引与模型一致性
FAISS 一个索引只能存同一嵌入模型的向量（维度+语义空间必须一致）。`incremental_update` 用 `manifest.json` 记录每个文件的 `mtime` 与对应 chunk id，只对新增/修改文件嵌入并 upsert，已删文件移除其向量；若检测到嵌入模型变更则拒绝增量、要求全量重建，避免污染索引。

### 3. 长任务网络中断
嵌入调用一次性处理上千块时易触发 `ConnectionResetError (10054)` 或让 Streamlit websocket 中断。改为每 40 块一批嵌入，批间回调进度保活，单批失败指数退避重试（2/4/8/16/32s）。

### 4. 上传文件名时间戳污染
早期版本给保存文件名加 `{时间戳}_` 前缀，导致同名文件重复堆积。后改为直接用原始文件名、重名覆盖，并在重复检测时自动剥离时间戳前缀做比对。

---

## 命令行工具

不想走网页 UI 时，可用脚本直接构建/更新索引：

```bash
python index_runner.py            # 智能模式：有索引则增量，无则全量
python index_runner.py --full     # 强制全量重建
python index_runner.py --incr     # 强制增量更新
```

一次性清理历史遗留的时间戳前缀文件名（同名保留最新）：

```bash
python cleanup_timestamps.py
```

---



