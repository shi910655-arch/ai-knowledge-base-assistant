import json
import logging
import os
from typing import List, Dict

logger = logging.getLogger(__name__)


# 大模型只允许返回这些字段：前三个接住前端的三段式展示（结论/依据/下一步），
# cited_chunks 标出实际用到的片段，界面据此高亮“被回答引用”的来源。
# （Claude 自带的 Citations 引用功能不能和结构化输出同时用，所以放在 schema 里。）
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "conclusion": {"type": "string", "description": "简要结论，直接回答问题"},
        "evidence": {"type": "string", "description": "依据摘要，指出结论来自哪份文档的哪些内容"},
        "next_step": {"type": "string", "description": "建议下一步或人工复核提示"},
        "cited_chunks": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "回答实际依据的资料片段编号（【资料片段N】中的 N）；没有依据时为空数组",
        },
    },
    "required": ["conclusion", "evidence", "next_step", "cited_chunks"],
    "additionalProperties": False,
}

# 强约束“只根据资料回答、无依据就说没找到”，对应项目主打的可信输出/防幻觉。
SYSTEM_PROMPT = (
    "你是企业知识库问答助手。只能依据用户提供的【资料片段】回答问题，"
    "不得编造资料中不存在的内容。若资料无法回答，请在 conclusion 中明确说明"
    "“文档中未找到相关依据”。evidence 要引用资料中的关键信息并注明出自哪份文档，"
    "next_step 给出人工复核或补充资料的建议，cited_chunks 列出实际用到的片段编号。"
    "全部用简体中文。"
)


def chunk_key(chunk: Dict[str, str]) -> str:
    """片段的唯一标识：多文档时各文档的片段编号会重复，所以带上来源文件名。"""
    return f"{chunk.get('source', '')}|{chunk.get('chunk_id', '')}"


def _format_context(chunks: List[Dict[str, str]]) -> str:
    """把片段拼成上下文，每段注明编号和来源文档，模型才能说清依据出自哪份文件。"""
    return "\n\n".join(
        f"【资料片段{i}】来源：{chunk.get('source') or '未命名文档'}\n{chunk.get('text', '')}"
        for i, chunk in enumerate(chunks, start=1)
    )


# 默认用 Claude Opus 5.5；可用环境变量 KB_MODEL 覆盖（如 claude-sonnet-5-5、claude-haiku-5-5）。
MODEL = os.getenv("KB_MODEL", "claude-opus-5-5")
# 思考深度（low / medium / high / xhigh / max）：Opus 5.5 的思考始终开启，effort 决定想多深、
# 花多少 token。依据现成片段作答用 medium 即可（也是 Opus 5.5 的默认值），这里显式写出。
EFFORT = os.getenv("KB_EFFORT", "medium")
# 单次请求超时（秒）。SDK 默认 10 分钟，网络出问题时页面会一直卡着。
TIMEOUT_SECONDS = float(os.getenv("KB_TIMEOUT", "60"))
# 思考也计入 max_tokens，给足余量，避免回答被截断成不完整的 JSON。
MAX_TOKENS = 16000


class AnswerUnavailable(Exception):
    """大模型这次没能给出可用的回答；异常信息是给用户看的原因。"""


def _llm_enabled() -> bool:
    """有凭证且未强制 Mock 时，走真实大模型。

    认 ANTHROPIC_API_KEY 和 ANTHROPIC_AUTH_TOKEN；用 `ant auth login` 登录的，
    设 KB_USE_LLM=1 即可启用（SDK 会自动读取登录信息）。
    """
    if os.getenv("KB_FORCE_MOCK") == "1":
        return False
    if os.getenv("KB_USE_LLM") == "1":
        return True
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def _generate_llm_answer(question: str, chunks: List[Dict[str, str]]) -> Dict[str, str]:
    """把检索到的片段作为上下文传给 Claude，生成结构化回答。

    调用失败、被拒答或回答被截断时抛 AnswerUnavailable，异常信息是给用户看的原因。
    """
    import anthropic

    context = _format_context(chunks)
    client = anthropic.Anthropic(timeout=TIMEOUT_SECONDS, max_retries=1)
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            output_config={
                "effort": EFFORT,
                "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
            },
            # 模型因安全策略拒答时，由服务端换用该模型默认的备用模型重试；
            # 不支持备用模型的模型会照常只用自己作答。
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[
                {
                    "role": "user",
                    "content": f"以下是检索到的资料：\n{context}\n\n请回答问题：{question}",
                }
            ],
        )
    # 先列具体的错误类型，再兜底：超时是连接错误的子类，要排在前面
    except anthropic.AuthenticationError as error:
        raise AnswerUnavailable("API Key 无效或已过期") from error
    except anthropic.PermissionDeniedError as error:
        raise AnswerUnavailable(f"当前凭证无权调用 {MODEL}") from error
    except anthropic.NotFoundError as error:
        raise AnswerUnavailable(f"模型 {MODEL} 不存在，请检查 KB_MODEL") from error
    except anthropic.RateLimitError as error:
        raise AnswerUnavailable("请求太频繁或额度不足，请稍后再试") from error
    except anthropic.BadRequestError as error:
        # error.message 里还带着状态码和请求 ID，给用户只看 API 返回的那句说明
        body = error.body if isinstance(error.body, dict) else {}
        detail = (body.get("error") or {}).get("message") or "请检查 KB_MODEL / KB_EFFORT"
        raise AnswerUnavailable(f"请求参数有误：{detail[:120]}") from error
    except anthropic.APIStatusError as error:
        raise AnswerUnavailable(f"Claude API 返回错误（HTTP {error.status_code}）") from error
    except anthropic.APITimeoutError as error:
        raise AnswerUnavailable(f"请求超过 {TIMEOUT_SECONDS:.0f} 秒未完成") from error
    except anthropic.APIConnectionError as error:
        raise AnswerUnavailable("连不上 Claude API，请检查网络") from error

    # 先看停止原因再读内容：被拒答或被截断时，正文不是完整的 JSON
    if response.stop_reason == "refusal":
        raise AnswerUnavailable("模型基于安全策略拒绝回答这个问题")
    if response.stop_reason == "max_tokens":
        raise AnswerUnavailable("回答超出长度上限被截断")
    text = next((block.text for block in response.content if block.type == "text"), "")
    try:
        answer = json.loads(text)
    except json.JSONDecodeError as error:
        raise AnswerUnavailable("模型返回的内容不是有效的 JSON") from error
    # 把模型给的片段编号（从 1 开始）换成片段标识，越界或重复的编号丢掉
    cited = []
    for number in answer.get("cited_chunks", []):
        if isinstance(number, int) and 1 <= number <= len(chunks):
            key = chunk_key(chunks[number - 1])
            if key not in cited:
                cited.append(key)
    answer["cited_chunks"] = cited
    return answer


def generate_answer(question: str, chunks: List[Dict[str, str]]) -> Dict[str, str]:
    """
    统一入口：优先真实大模型，失败或未配置 key 时自动回退到 Mock，保证演示不中断。
    """
    if not question.strip() or not chunks:
        # 空问题/无片段的提示语与 Mock 一致，直接复用
        return generate_mock_answer(question, chunks)

    # 相关度门槛：检索到的片段都不够相关，就直说没找到——
    # 既避免把无关内容当证据（防幻觉），也省掉一次无意义的大模型调用。
    from services import retrieval_service

    # 只把过了门槛的片段交给模型：Top-K 里混着的低相关片段不当作依据
    relevant = [chunk for chunk in chunks if retrieval_service.is_relevant(chunk)]
    if not relevant:
        return {
            "conclusion": "文档中未找到与该问题相关的内容。",
            "evidence": "检索到的片段与问题相关度过低，未作为回答依据。",
            "next_step": "请换一种说法提问，或上传包含相关内容的文档后重试。",
            "cited_chunks": [],
        }

    if _llm_enabled():
        try:
            return _generate_llm_answer(question, relevant)
        except AnswerUnavailable as error:
            reason = str(error)
            logger.warning("大模型调用失败，回退本地 Mock：%s", reason, exc_info=error.__cause__)
        except Exception:  # 未预料的错误也不让页面崩掉；详细信息只写日志，不展示给用户
            reason = "调用时出现未预期的错误"
            logger.exception("大模型调用出现未预期的错误，回退本地 Mock")
        fallback = generate_mock_answer(question, relevant)
        fallback["conclusion"] = f"（大模型暂不可用：{reason}。以下为本地检索摘要）" + fallback["conclusion"]
        return fallback

    return generate_mock_answer(question, relevant)


def generate_mock_answer(question: str, chunks: List[Dict[str, str]]) -> Dict[str, str]:
    """
    Generate a stable mock answer based on retrieved chunks.
    This is not a real LLM call. It is designed for MVP demonstration.
    """
    if not question.strip():
        return {
            "conclusion": "请输入问题后再生成回答。",
            "evidence": "当前没有可用问题。",
            "next_step": "上传文档并输入与文档内容相关的问题。",
            "cited_chunks": [],
        }

    if not chunks:
        return {
            "conclusion": "当前没有检索到可用文档片段。",
            "evidence": "请先上传 TXT 或 MD 文档。",
            "next_step": "上传资料后重新提问。",
            "cited_chunks": [],
        }

    best_chunk = chunks[0].get("text", "").replace("\n", " ")
    conclusion = (
        f"根据已上传文档，问题“{question}”可以优先参考检索到的高相关片段。"
        "当前版本使用本地检索与 Mock 回答，用于展示 RAG 问答流程。"
    )

    evidence = (
        "系统已根据问题从文档中检索出相关内容。"
        f"最高相关片段摘要：{best_chunk[:180]}"
        + ("..." if len(best_chunk) > 180 else "")
    )

    next_step = (
        "建议人工复核引用片段后再使用答案。后续可接入 Claude、OpenAI 或 DeepSeek API，"
        "把检索片段作为上下文传入模型，生成更自然的回答。"
    )

    return {
        "conclusion": conclusion,
        "evidence": evidence,
        "next_step": next_step,
        "cited_chunks": [chunk_key(chunks[0])],  # Mock 只用了最相关的一个片段
    }


def build_markdown_answer(question: str, answer: Dict[str, str], chunks: List[Dict[str, str]]) -> str:
    """
    Build Markdown content for export.
    """
    lines = [
        "# AI企业知识库问答结果",
        "",
        "## 问题",
        question,
        "",
        "## 简要结论",
        answer.get("conclusion", ""),
        "",
        "## 依据摘要",
        answer.get("evidence", ""),
        "",
        "## 建议下一步",
        answer.get("next_step", ""),
        "",
        "## 引用来源",
    ]

    cited = set(answer.get("cited_chunks", []))
    for index, chunk in enumerate(chunks, start=1):
        lines.extend(
            [
                "",
                f"### 引用片段 {index}" + ("（被回答引用）" if chunk_key(chunk) in cited else ""),
                f"- 来源文档：{chunk.get('source', '') or '未命名文档'}",
                f"- 片段编号：{chunk.get('chunk_id', '')}",
                f"- 相关分数：{chunk.get('score', '')}",
                "",
                chunk.get("text", ""),
            ]
        )

    return "\n".join(lines)
