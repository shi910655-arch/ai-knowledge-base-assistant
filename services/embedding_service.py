"""
本地向量（embedding）服务。

用智源开源的中文向量模型 bge-small-zh-v1.5 把文本转成向量，
让检索能理解“语义相近”而不只是“字面相同”（如“报销”≈“费用申请”）。

模型跑在本地、不花钱、不需要 API。若环境未安装 sentence-transformers，
is_available() 返回 False，检索层会自动退回纯 BM25，保证应用仍可运行。
"""
from typing import List

import numpy as np


MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# bge 官方建议：给“查询”加一段指令前缀，检索短句时效果更好；片段本身不加。
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

_model = None            # 懒加载的模型实例
_available = None        # 向量检索是否可用（None=未检测）
_unavailable_reason = "" # 不可用的原因，供界面提示
_cache = {}              # {文本: 向量}，避免重复编码同一段文字


class EmbeddingUnavailable(RuntimeError):
    """向量模型无法加载（如下载失败），调用方应退回纯 BM25。"""


def is_available() -> bool:
    """向量检索是否可用：装了 sentence-transformers，且模型没有加载失败过。"""
    global _available, _unavailable_reason
    if _available is None:
        try:
            import sentence_transformers  # noqa: F401
            _available = True
        except Exception:
            _available = False
            _unavailable_reason = "未安装 sentence-transformers"
    return _available


def unavailable_reason() -> str:
    """向量检索不可用的原因；可用时为空字符串。"""
    return "" if is_available() else _unavailable_reason


def _get_model():
    """首次调用时加载模型（约 100MB，首次会自动下载并缓存到本地）。

    下载或加载失败（如访问不了 Hugging Face）时，记下原因并把向量检索标为不可用，
    之后的检索直接走纯 BM25，不会每次提问都重试下载。
    """
    global _model, _available, _unavailable_reason
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
        except Exception as error:
            _available = False
            _unavailable_reason = f"向量模型加载失败（{type(error).__name__}）"
            raise EmbeddingUnavailable(_unavailable_reason) from error
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """把一组文本编码为归一化向量（便于用点积直接算余弦相似度）。带缓存。"""
    model = _get_model()
    missing = [t for t in texts if t not in _cache]
    if missing:
        vectors = model.encode(missing, normalize_embeddings=True)
        for text, vector in zip(missing, vectors):
            _cache[text] = np.asarray(vector, dtype=np.float32)
    return np.array([_cache[t] for t in texts])


def embed_query(question: str) -> np.ndarray:
    """编码查询语句（自动加上 bge 推荐的指令前缀）。"""
    return embed_texts([QUERY_INSTRUCTION + question])[0]
