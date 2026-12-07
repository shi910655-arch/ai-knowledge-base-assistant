"""
检索评测脚本：用 eval/eval_set.json 里的用例，量化检索和相关度门槛的效果。

用例分四类（type 字段）：
- 原词：问题和文档用词基本一致
- 换说法：问题换了说法，和文档字面重合少，考验语义检索
- 无答案-同主题：问题和文档同一主题，但文档里没有答案，考验防幻觉（最难）
- 无关：和文档无关的问题

指标：
- 能回答的问题（原词 / 换说法）：
  - Top-1 / Top-3 命中率：期望关键词出现在第 1 个 / 前 3 个片段里
  - 来源路由命中率：Top-1 片段是否来自期望的文档
  - 门槛放行率：没有被相关度门槛误判为“未找到”
- 不该回答的问题（无答案-同主题 / 无关）：
  - 拒答准确率：被相关度门槛判为“未找到相关内容”

用法（在项目根目录）：
    python eval/evaluate.py
"""
import json
import os
import sys
from collections import defaultdict

# 允许从项目根目录直接运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import embedding_service  # noqa: E402
from services.document_service import split_text_into_chunks  # noqa: E402
from services.retrieval_service import has_relevant, retrieve_top_k  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_K = 3
ANSWERABLE = ("原词", "换说法")
UNANSWERABLE = ("无答案-同主题", "无关")


def load_chunks(doc_paths):
    """加载并切分所有文档，片段标记来源。"""
    chunks = []
    for rel_path in doc_paths:
        path = os.path.join(ROOT, rel_path)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for chunk in split_text_into_chunks(text):
            chunk["source"] = os.path.basename(rel_path)
            chunks.append(chunk)
    return chunks


def case_type(case):
    if case.get("type"):
        return case["type"]
    return "无关" if case.get("expect_relevant") is False else "原词"


def pct(hits, total):
    return f"{hits}/{total} = {hits / total:.0%}" if total else "-"


def evaluate(verbose=True):
    """跑一遍评测集，返回 {用例类型: {指标: 计数}}；verbose 时逐条打印。"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_set.json"), encoding="utf-8") as f:
        spec = json.load(f)

    chunks = load_chunks(spec["docs"])
    log = print if verbose else (lambda *args, **kwargs: None)
    log(f"文档 {len(spec['docs'])} 个，切出片段 {len(chunks)} 个，用例 {len(spec['cases'])} 条\n")

    stats = defaultdict(lambda: defaultdict(int))
    for case in spec["cases"]:
        question, kind = case["question"], case_type(case)
        results = retrieve_top_k(question, chunks, top_k=TOP_K)
        s = stats[kind]
        s["total"] += 1
        passed = has_relevant(results)

        if kind in UNANSWERABLE:
            s["refused"] += int(not passed)
            log(f"[{kind}] {'✓ 拒答' if not passed else '✗ 放行'}  {question}")
            continue

        keyword = case["expect_keyword"]
        texts = [r.get("text", "") for r in results]
        hit1 = bool(texts) and keyword in texts[0]
        hit3 = any(keyword in t for t in texts)
        src_ok = bool(results) and results[0].get("source") == case.get("expect_source")
        s["top1"] += int(hit1)
        s["top3"] += int(hit3)
        s["passed"] += int(passed)
        if case.get("expect_source"):
            s["src_total"] += 1
            s["src"] += int(src_ok)
        log(
            f"[{kind}] {'✓' if hit3 else '✗'}  {question}  (期望含“{keyword}”，"
            f"Top1={'中' if hit1 else '否'}，来源={'对' if src_ok else '错'}，"
            f"门槛={'放行' if passed else '误拒'})"
        )

    return stats


def main():
    stats = evaluate()
    mode = (
        "BM25 + 向量混合检索"
        if embedding_service.is_available()
        else f"纯 BM25（{embedding_service.unavailable_reason()}）"
    )
    print(f"\n=== 汇总（{mode}）===")
    for kind in ANSWERABLE:
        s = stats.get(kind)
        if s:
            print(
                f"{kind}（{s['total']} 条）：Top-1 {pct(s['top1'], s['total'])}，"
                f"Top-3 {pct(s['top3'], s['total'])}，来源路由 {pct(s['src'], s['src_total'])}，"
                f"门槛放行 {pct(s['passed'], s['total'])}"
            )
    for kind in UNANSWERABLE:
        s = stats.get(kind)
        if s:
            print(f"{kind}（{s['total']} 条）：拒答准确率 {pct(s['refused'], s['total'])}")


if __name__ == "__main__":
    main()
