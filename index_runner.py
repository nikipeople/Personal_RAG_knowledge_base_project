"""从代码层面完成 knowledge/ 下文档的切片、向量化与索引更新。
用法：
    python index_runner.py            # 智能模式：有索引则增量，无则全量
    python index_runner.py --full      # 强制全量重建
    python index_runner.py --incr      # 强制增量更新
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_core import (
    build_index,
    get_index_meta,
    incremental_update,
    load_documents,
    split_documents,
)

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
INDEX_FILE = os.path.join("faiss_store", "index.faiss")


def _pg(msg, p):
    print(f"  {msg} ({p * 100:.0f}%)")


def full_build():
    print(f"[*] 全量构建：扫描 {KNOWLEDGE_DIR}")
    docs = load_documents(KNOWLEDGE_DIR, progress_callback=_pg)
    print(f"  载入 {len(docs)} 个文档")
    if not docs:
        print("[!] knowledge/ 下无可索引文档，已终止。")
        return
    chunks = split_documents(docs, progress_callback=_pg)
    print(f"  切片为 {len(chunks)} 个文本块")
    meta = build_index(chunks, progress_callback=_pg)
    print(f"[+] 全量完成：{meta}")


def incremental():
    print(f"[*] 增量更新：比对 {KNOWLEDGE_DIR}")
    summary = incremental_update(KNOWLEDGE_DIR, progress_callback=_pg)
    print(f"[+] 增量完成：{summary}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    has_index = os.path.exists(INDEX_FILE) and get_index_meta() is not None

    if mode == "--full":
        full_build()
    elif mode == "--incr":
        if not has_index:
            print("[!] 尚无索引，增量需先有全量索引。改为全量构建。")
            full_build()
        else:
            incremental()
    else:
        if has_index:
            print("[*] 检测到已有索引，执行增量更新（--full 可强制全量）。")
            incremental()
        else:
            print("[*] 未检测到索引，执行全量构建。")
            full_build()


if __name__ == "__main__":
    main()
