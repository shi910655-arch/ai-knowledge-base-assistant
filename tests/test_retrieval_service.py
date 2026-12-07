"""检索：BM25 打分、相关度门槛、向量模型加载失败时退回 BM25。"""
import sys
import types
import unittest
from unittest import mock

from services import embedding_service
from services import retrieval_service as rs
from services.document_service import split_text_into_chunks
from tests import bm25_only


def make_chunks(*texts):
    return [{"chunk_id": f"片段 {i}", "source": "a.md", "text": t} for i, t in enumerate(texts, 1)]


class Bm25Test(unittest.TestCase):
    def setUp(self):
        self.enterContext(bm25_only())

    def test_term_in_half_of_chunks_still_scores(self):
        # rank_bm25 原版 BM25Okapi 对恰好出现在一半片段里的词给 0 分，这里不能是 0
        chunks = make_chunks("差旅报销十个工作日内提交。", "大额报销需要审批。", "年假五天。", "加班费按国家规定。")
        results = rs.retrieve_top_k("报销", chunks, top_k=4)
        matched = [r for r in results if "报销" in r["text"]]
        self.assertEqual(len(matched), 2)
        self.assertTrue(all(r["_bm25"] > 0 for r in matched), matched)
        self.assertTrue(rs.has_relevant(results))

    def test_no_overlap_is_refused(self):
        chunks = make_chunks("差旅报销十个工作日内提交。", "年假五天。")
        results = rs.retrieve_top_k("明天北京会下雨吗", chunks)
        self.assertFalse(rs.has_relevant(results), results)

    def test_best_match_first(self):
        chunks = make_chunks("年假五天。", "加班费按国家规定支付。", "差旅报销十个工作日内提交。")
        self.assertIn("加班费", rs.retrieve_top_k("加班费怎么算", chunks)[0]["text"])

    def test_empty_knowledge_base(self):
        self.assertEqual(rs.retrieve_top_k("年假", []), [])


class VectorFallbackTest(unittest.TestCase):
    """向量模型下载或加载失败：只尝试加载一次，之后一直走纯 BM25。"""

    def test_model_load_failure_falls_back_to_bm25(self):
        attempts = []

        class FailingModel:
            def __init__(self, *args, **kwargs):
                attempts.append(1)
                raise OSError("We couldn't connect to 'https://huggingface.co' to load this model")

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = FailingModel
        self.enterContext(mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}))
        for name, value in (("_model", None), ("_available", None), ("_unavailable_reason", ""), ("_cache", {})):
            self.enterContext(mock.patch.object(embedding_service, name, value))

        chunks = split_text_into_chunks("# 手册\n\n## 年假\n\n入职满一年可享受五天年假。\n\n## 加班\n\n加班按国家规定支付加班费。")
        self.assertTrue(embedding_service.is_available())

        results = rs.retrieve_top_k("年假有几天", chunks)
        self.assertIn("年假", results[0]["text"])
        self.assertTrue(rs.has_relevant(results))
        self.assertFalse(embedding_service.is_available())
        self.assertIn("加载失败", embedding_service.unavailable_reason())

        rs.retrieve_top_k("加班费", chunks)
        self.assertEqual(len(attempts), 1, "每次提问都重新下载模型会让页面卡住")


if __name__ == "__main__":
    unittest.main()
