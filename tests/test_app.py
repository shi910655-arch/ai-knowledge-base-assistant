"""用 Streamlit 的 AppTest 驱动整个页面（本地摘要模式，不联网）。"""
import io
import os
import types
import unittest
from unittest import mock

import streamlit
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

from tests import ROOT, Upload, bm25_only

APP = os.path.join(ROOT, "app.py")
EVIL = ("# 测试文档\n\n## 报销\n\n差旅报销须在十个工作日内提交 <img src=x onerror=alert(1)> <b>粗体</b>\n\n第二段。").encode()


def blank_pdf():
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    return buf.getvalue()


class AppPageTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"KB_FORCE_MOCK": "1"}))
        self.enterContext(bm25_only())
        # AppTest 没法操作 st.file_uploader，改成返回 self.uploads.files 里的文件
        self.uploads = types.SimpleNamespace(files=[])
        self.enterContext(mock.patch.object(streamlit, "file_uploader", lambda *a, **k: list(self.uploads.files)))

    def run_app(self):
        return AppTest.from_file(APP, default_timeout=120).run()

    def test_bad_files_are_reported_not_crashing(self):
        with open(os.path.join(ROOT, "sample_docs", "hr_reimbursement_policy.md"), "rb") as f:
            good = f.read()
        self.uploads.files = [Upload("hr_reimbursement_policy.md", good), Upload("broken.pdf", b"%PDF-1.4 junk"),
                              Upload("scan.pdf", blank_pdf())]
        at = self.run_app()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        warnings = " ".join(e.value for e in at.warning)
        self.assertIn("broken.pdf", warnings)
        self.assertIn("无法解析", warnings)
        self.assertIn("scan.pdf", warnings)
        self.assertIn("没有读到文字", warnings)
        self.assertTrue(any("已解析 1 个文档" in e.value for e in at.toast), [e.value for e in at.toast])
        self.assertGreater(len(at.session_state["chunks"]), 0)

    def test_file_names_and_questions_escaped_in_sidebar(self):
        self.uploads.files = [Upload("<i>evil</i>.md", EVIL)]
        at = self.run_app()
        at.text_area[0].input("报销<b>多久</b>提交？")
        at.button[0].click().run()
        html = "\n".join(str(e.value) for e in at.markdown if getattr(e, "allow_html", False))
        self.assertIn("&lt;i&gt;evil&lt;/i&gt;.md", html)
        self.assertIn("报销&lt;b&gt;多久&lt;/b&gt;提交", html)
        self.assertNotIn("<i>evil", html)
        self.assertNotIn("<b>多久", html)

    def test_ask_cite_history_and_clear(self):
        self.uploads.files = [Upload("evil.md", EVIL)]
        at = self.run_app()
        at.text_area[0].input("报销要多久内提交？")
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["answer"])

        # 只有允许 HTML 的元素才可能被注入；文档内容在那里必须是转义后的
        html = "\n".join(str(e.value) for e in at.markdown if getattr(e, "allow_html", False))
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)
        self.assertNotIn("<img src=x", html)

        labels = [e.label for e in at.expander]
        self.assertTrue(any(label.startswith(":green-badge[已引用]") for label in labels), labels)

        history = at.session_state["history"]
        self.assertEqual([h["question"] for h in history], ["报销要多久内提交？"])
        self.assertFalse(os.path.exists(os.path.join(ROOT, "data", "history.json")))
        self.assertEqual(self.run_app().session_state["history"], [], "别的访客不应看到这条历史")

        # 移除全部文件：知识库清空、提问按钮禁用、旧回答清掉
        self.uploads.files = []
        at.run()
        self.assertEqual(at.session_state["chunks"], [])
        self.assertIsNone(at.session_state["doc_stats"])
        self.assertTrue(at.button[0].disabled)
        self.assertIsNone(at.session_state["answer"])


if __name__ == "__main__":
    unittest.main()
