"""一次性清理：去除 knowledge/ 下文件名的时间戳前缀（YYYYMMDD_HHMMSS_），
同名（归一化后）只保留时间戳最新的一份，删除旧重复。运行后需重建索引。"""
import os
import re
import sys

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
TS_RE = re.compile(r"^(\d{8})_(\d{6})_(.+)$")


def main():
    files = []
    for root, _, names in os.walk(KNOWLEDGE_DIR):
        for n in names:
            files.append(os.path.join(root, n))

    groups = {}  # normalized_name -> [(ts_int, path)]
    for p in files:
        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        m = TS_RE.match(stem)
        if not m:
            continue
        ts_int = int(m.group(1) + m.group(2))
        norm = m.group(3) + ext
        groups.setdefault(norm, []).append((ts_int, p))

    deleted = 0
    renamed = 0
    for norm, items in groups.items():
        items.sort(key=lambda x: x[0], reverse=True)  # 最新在前
        keep_ts, keep_path = items[0]
        # 删除旧重复
        for _ts, p in items[1:]:
            os.remove(p)
            deleted += 1
            print(f"  删除重复: {os.path.basename(p)}")
        # 重命名保留文件为归一化名（去掉时间戳前缀）
        dest = os.path.join(os.path.dirname(keep_path), norm)
        if dest != keep_path:
            # 若归一化名已存在（非时间戳版），比较 mtime 保留较新
            if os.path.exists(dest):
                if os.path.getmtime(dest) >= os.path.getmtime(keep_path):
                    os.remove(keep_path)
                    deleted += 1
                    print(f"  保留已有: {norm}（删除时间戳版）")
                    continue
                else:
                    os.remove(dest)
                    deleted += 1
                    print(f"  覆盖旧版: {norm}")
            os.rename(keep_path, dest)
            renamed += 1
            print(f"  重命名: {os.path.basename(keep_path)} -> {norm}")

    print(f"\n[+] 完成：删除重复 {deleted} 个，重命名 {renamed} 个。请重建索引。")
    return 0 if (deleted or renamed) else 1


if __name__ == "__main__":
    sys.exit(main())
