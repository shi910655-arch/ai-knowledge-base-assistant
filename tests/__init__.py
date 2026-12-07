"""自动化测试。在项目根目录运行：python -m unittest -v"""
import os
from contextlib import contextmanager
from unittest import mock

from services import embedding_service

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextmanager
def bm25_only():
    """测试期间关闭向量检索，结果不受本机是否下载了向量模型影响。"""
    with mock.patch.object(embedding_service, "_available", False), \
            mock.patch.object(embedding_service, "_unavailable_reason", "测试中关闭向量检索"):
        yield


class Upload:
    """模拟 Streamlit 的上传文件对象。"""

    def __init__(self, name, data):
        self.name, self._data, self.size = name, data, len(data)

    def getvalue(self):
        return self._data
