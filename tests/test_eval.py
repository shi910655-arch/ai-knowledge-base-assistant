"""检索评测回归：纯 BM25 模式下的指标不能比现在差。

阈值就是当前的成绩。改了切分、分词或打分后如果这里失败，先跑 python eval/evaluate.py
看具体哪几条变了；确实变好了就把阈值调高。
"""
import unittest

from eval.evaluate import evaluate
from tests import bm25_only


class EvalRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with bm25_only():
            cls.stats = evaluate(verbose=False)

    def test_exact_wording(self):
        s = self.stats["原词"]
        self.assertEqual((s["top1"], s["top3"], s["passed"]), (s["total"], s["total"], s["total"]), dict(s))

    def test_paraphrased(self):
        s = self.stats["换说法"]
        self.assertGreaterEqual(s["top1"], 10, dict(s))
        self.assertGreaterEqual(s["top3"], 13, dict(s))
        self.assertGreaterEqual(s["src"], 13, dict(s))
        self.assertGreaterEqual(s["passed"], 15, dict(s))

    def test_unrelated_questions_refused(self):
        s = self.stats["无关"]
        self.assertEqual(s["refused"], s["total"], dict(s))

    def test_same_topic_without_answer(self):
        self.assertGreaterEqual(self.stats["无答案-同主题"]["refused"], 1, dict(self.stats["无答案-同主题"]))


if __name__ == "__main__":
    unittest.main()
