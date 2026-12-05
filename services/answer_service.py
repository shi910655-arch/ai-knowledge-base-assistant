import json
import logging
import os
from typing import List, Dict

logger = logging.getLogger(__name__)


# 回答的字段：前三个接住前端的三段式展示（结论/依据/下一步），
# cited_chunks 标出实际用到的片段，界面据此高亮“被回答引用”的来源。
# DeepSeek 的 JSON 模式只保证输出是合法 JSON、不强制字段，所以格式写在提示词里
# （文档要求提示词含“json”字样并给出示例），返回后再由 _parse_answer 检查。
ANSWER_FIELDS = ("conclusion", "evidence", "next_step")

# 强约束“只根据资料回答、无依据就说没找到”，对应项目主打的可信输出/防幻觉。
SYSTEM_PROMPT = (
    "你是企业知识库问答助手。只能依据用户提供的【资料片段】回答问题，"
    "不得编造资料中不存在的内容。若资料无法回答，请在 conclusion 中明确说明"
    "“文档中未找到相关依据”。evidence 要引用资料中的关键信息并注明出自哪份文档，"
    "next_step 给出人工复核或补充资料的建议，cited_chunks 列出实际用到的片段编号"
    "（【资料片段N】中的 N，没有依据时为空数组）。全部用简体中文。\n"
    "只输出一个 json 对象，不要输出其他内容。格式示例：\n"
    '{"conclusion": "简要结论", "evidence": "依据摘要", "next_step": "建议下一步", "cited_chunks": [1]}'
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


# DeepSeek 的 OpenAI 兼容接口；KB_BASE_URL 也可以改成其他兼容 OpenAI 格式的服务。
BASE_URL = os.getenv("KB_BASE_URL", "https://api.deepseek.com")
# 默认 deepseek-flash（通用、便宜）；可用 KB_MODEL 换成 deepseek-v4-pro。
MODEL = os.getenv("KB_MODEL", "deepseek-flash")
# DeepSeek 默认先思考再回答，思考的 token 按输出计费。依据现成片段作答不需要深度推理，
# 默认关掉思考；设 KB_THINKING=1 打开。
THINKING = os.getenv("KB_THINKING") == "1"
# 单次请求超时（秒）。SDK 默认 10 分钟，网络出问题时页面会一直卡着。
TIMEOUT_SECONDS = float(os.getenv("KB_TIMEOUT", "60"))
# JSON 回答通常不到 1K token；打开思考时思考内容也计入 max_tokens，要给足余量，避免被截断。
MAX_TOKENS = 32000 if THINKING else 4096
# JSON 模式偶尔会返回空内容（DeepSeek 文档提到的已知情况），遇到时重试一次。
EMPTY_RETRIES = 1


class AnswerUnavailable(Exception):
    """大模型这次没能给出可用的回答；异常信息是给用户看的原因。"""


def _llm_enabled() -> bool:
    """设置了 DEEPSEEK_API_KEY 且未强制 Mock 时，走真实大模型。"""
    if os.getenv("KB_FORCE_MOCK") == "1":
        return False
    return bool(os.getenv("DEEPSEEK_API_KEY"))


def _error_detail(error) -> str:
    """接口返回的错误说明（不含状态码、请求 ID 等）。

    OpenAI SDK 的 error.body 有时是整个响应体，有时已经取出了其中的 error 对象，两种都处理。
    """
    body = error.body if isinstance(error.body, dict) else {}
    if isinstance(body.get("error"), dict):
        body = body["error"]
    return str(body.get("message") or "")[:120]


def _parse_answer(text: str, chunks: List[Dict[str, str]]) -> Dict:
    """检查模型返回的 JSON：必须有结论，其他字段缺了就留空；片段编号换成片段标识。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise AnswerUnavailable("模型返回的内容不是有效的 JSON") from error
    if not isinstance(data, dict) or not str(data.get("conclusion") or "").strip():
        raise AnswerUnavailable("模型返回的 JSON 缺少结论")

    answer = {field: str(data.get(field) or "") for field in ANSWER_FIELDS}
    numbers = data.get("cited_chunks")
    cited = []
    for number in numbers if isinstance(numbers, list) else []:
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number)  # 偶尔会写成字符串 "1"
        # 编号从 1 开始；布尔值也算 int，要排除；越界或重复的丢掉
        if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= len(chunks):
            key = chunk_key(chunks[number - 1])
            if key not in cited:
                cited.append(key)
    answer["cited_chunks"] = cited
    return answer


def _generate_llm_answer(question: str, chunks: List[Dict[str, str]]) -> Dict[str, str]:
    """把检索到的片段作为上下文传给 DeepSeek，生成结构化回答。

    调用失败、回答被截断或被拦截时抛 AnswerUnavailable，异常信息是给用户看的原因。
    """
    import openai

    client = openai.OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=BASE_URL,
        timeout=TIMEOUT_SECONDS,
        max_retries=1,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"以下是检索到的资料：\n{_format_context(chunks)}\n\n请回答问题：{question}",
        },
    ]

    for _ in range(EMPTY_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                # thinking 是 DeepSeek 自己的参数，OpenAI SDK 里没有，放在 extra_body 里发送
                extra_body={"thinking": {"type": "enabled" if THINKING else "disabled"}},
            )
        # 先列具体的错误类型，再兜底：超时是连接错误的子类，要排在前面
        except openai.AuthenticationError as error:
            raise AnswerUnavailable("DeepSeek API Key 无效") from error
        except openai.PermissionDeniedError as error:
            raise AnswerUnavailable(f"当前 API Key 无权调用 {MODEL}") from error
        except openai.NotFoundError as error:
            raise AnswerUnavailable(f"模型 {MODEL} 不存在，请检查 KB_MODEL 和 KB_BASE_URL") from error
        except openai.RateLimitError as error:
            raise AnswerUnavailable("请求太频繁，请稍后再试") from error
        except (openai.BadRequestError, openai.UnprocessableEntityError) as error:
            detail = _error_detail(error) or "请检查 KB_MODEL / KB_THINKING"
            raise AnswerUnavailable(f"请求参数有误：{detail}") from error
        except openai.APIStatusError as error:
            if error.status_code == 402:
                raise AnswerUnavailable("DeepSeek 账户余额不足，请充值后再试") from error
            if error.status_code == 503:
                raise AnswerUnavailable("DeepSeek 服务繁忙，请稍后再试") from error
            raise AnswerUnavailable(f"DeepSeek API 返回错误（HTTP {error.status_code}）") from error
        except openai.APITimeoutError as error:
            raise AnswerUnavailable(f"请求超过 {TIMEOUT_SECONDS:.0f} 秒未完成") from error
        except openai.APIConnectionError as error:
            raise AnswerUnavailable("连不上 DeepSeek API，请检查网络") from error

        choice = response.choices[0]
        # 先看结束原因再读内容：被截断、被拦截或被中断时，正文不是完整的 JSON
        if choice.finish_reason == "length":
            raise AnswerUnavailable("回答超出长度上限被截断")
        if choice.finish_reason == "content_filter":
            raise AnswerUnavailable("回答被内容安全审核拦截")
        if choice.finish_reason in ("insufficient_system_resource", "aborted"):
            raise AnswerUnavailable("DeepSeek 推理资源不足，生成被中断，请稍后再试")
        text = (choice.message.content or "").strip()
        if text:
            return _parse_answer(text, chunks)
    raise AnswerUnavailable("模型返回了空内容")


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
        "建议人工复核引用片段后再使用答案。设置 DEEPSEEK_API_KEY 后，"
        "检索片段会作为上下文交给 DeepSeek，生成更自然的回答。"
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
