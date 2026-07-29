"""个人知识库 RAG 配置：品牌文案与检索参数（可通过环境变量覆盖）。"""
import os

KB_BRAND_NAME = os.getenv("KB_BRAND_NAME", "个人知识库")
KB_SCENE_DESC = os.getenv("KB_SCENE_DESC", "笔记 / 读书摘录 / 学习资料")
KB_SIMPLE_DESC = os.getenv("KB_SIMPLE_DESC", "你可以问我关于个人笔记与资料的任何问题")

PAGE_TITLE = os.getenv("KB_PAGE_TITLE", "个人知识库问答助手")
PAGE_ICON = os.getenv("KB_PAGE_ICON", "📚")

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
