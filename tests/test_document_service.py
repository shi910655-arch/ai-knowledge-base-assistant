"""文档解析：编码识别、Word 表格与标题样式。"""
import io
import unittest

import docx

from services import document_service as ds
from tests import Upload


def read(name, data):
    return ds.read_uploaded_file(Upload(name, data))


class TextEncodingTest(unittest.TestCase):
    MD = "# 员工手册\n\n## 年假\n\n入职满一年可享受五天年假。\n"
    TXT = "公司规定：报销需十个工作日内提交。"

    def test_markdown_headings_become_chunk_headings(self):
        chunks = ds.split_text_into_chunks(read("a.md", self.MD.encode("utf-8")))
        self.assertEqual([c["heading"] for c in chunks], ["员工手册 > 年假"])

    def test_utf8_bom_gives_same_chunks(self):
        plain = ds.split_text_into_chunks(read("a.md", self.MD.encode("utf-8")))
        bom = ds.split_text_into_chunks(read("a.md", b"\xef\xbb\xbf" + self.MD.encode("utf-8")))
        self.assertEqual(bom, plain)

    def test_utf16_with_bom(self):
        for encoding in ("utf-16", "utf-16-le", "utf-16-be"):
            with self.subTest(encoding=encoding):
                text = self.TXT if encoding == "utf-16" else "﻿" + self.TXT
                got = read("a.txt", text.encode(encoding))
                self.assertEqual(ds.normalize_text(got), self.TXT)

    def test_gbk(self):
        self.assertEqual(read("a.txt", self.TXT.encode("gbk")), self.TXT)

    def test_undecodable_bytes_do_not_lose_text(self):
        self.assertIn("abc", read("a.txt", b"\xff\xff\xff abc"))


class DocxTest(unittest.TestCase):
    @staticmethod
    def _save(document):
        buf = io.BytesIO()
        document.save(buf)
        return buf.getvalue()

    def setUp(self):
        d = docx.Document()
        d.add_heading("差旅报销标准", level=1)
        d.add_paragraph("各级员工住宿标准见下表。")
        table = d.add_table(rows=3, cols=3)
        rows = [("职级", "一线城市", "其他城市"), ("普通员工", "500 元", "350 元"), ("经理", "700 元", "500 元")]
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                table.cell(r, c).text = value
        d.add_paragraph("超出标准部分由个人承担。")
        chinese_heading = d.styles.add_style("标题 2", 1)
        d.add_paragraph("考勤制度").style = chinese_heading
        d.add_paragraph("上班时间为九点到六点。")
        self.text = read("p.docx", self._save(d))

    def test_table_rows_keep_header_labels(self):
        self.assertIn("职级：经理｜一线城市：700 元｜其他城市：500 元", self.text)

    def test_document_order_is_kept(self):
        t = self.text
        self.assertLess(t.index("见下表"), t.index("职级：普通员工"))
        self.assertLess(t.index("职级：普通员工"), t.index("超出标准"))

    def test_chinese_heading_style(self):
        self.assertIn("## 考勤制度", self.text)

    def test_table_rows_stay_under_their_heading(self):
        chunks = ds.split_text_into_chunks(self.text)
        self.assertTrue(any(c["heading"] == "差旅报销标准" and "700 元" in c["text"] for c in chunks), chunks)

    def test_merged_header_cell_not_repeated(self):
        d = docx.Document()
        table = d.add_table(rows=2, cols=3)
        table.cell(0, 0).text = "项目"
        table.cell(0, 1).merge(table.cell(0, 2)).text = "标准"
        table.cell(1, 0).text = "餐补"
        table.cell(1, 1).text = "每日 100 元"
        self.assertEqual(read("m.docx", self._save(d)).count("标准"), 1)

    def test_heading_level(self):
        styles = ("Heading 1", "Heading 3", "标题 2", "标题", "Title", "Normal", "正文")
        self.assertEqual([ds._heading_level(s) for s in styles], [1, 3, 2, 1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
