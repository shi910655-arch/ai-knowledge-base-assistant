"""回答生成：用真实的 openai SDK 加模拟的 HTTP 层测 DeepSeek 调用，不联网、不花钱。"""
import importlib
import json
import logging
import os
import unittest
from unittest import mock

import openai

try:  # openai 3.x 基于 httpx2，1.x / 2.x 基于 httpx
    import httpx2 as httpx
except ImportError:
    import httpx

from services import answer_service as ans
from tests import bm25_only

REL = {"chunk_id": "片段 1", "source": "hr.md", "text": "【差旅报销】十个工作日内提交。", "_bm25": 2.0, "_vec": 0.0, "score": 2.0}
REL2 = {"chunk_id": "片段 2", "source": "hr.md", "text": "【大额报销】超过五千元需审批。", "_bm25": 1.5, "_vec": 0.0, "score": 1.5}
IRR = {"chunk_id": "片段 1", "source": "ai.md", "text": "AI 工具使用规范。", "_bm25": 0.0, "_vec": 0.0, "score": 0.0}

GOOD = json.dumps({"conclusion": "十个工作日内提交。", "evidence": "出自 hr.md。", "next_step": "复核。",
                   "cited_chunks": [1]}, ensure_ascii=False)
ENV_KEYS = ("DEEPSEEK_API_KEY", "KB_MODEL", "KB_THINKING", "KB_BASE_URL", "KB_TIMEOUT", "KB_FORCE_MOCK")


def ok(content, finish="stop"):
    body = {
        "id": "x", "object": "chat.completion", "created": 0, "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": finish, "logprobs": None,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
    return lambda request: httpx.Response(200, json=body)


def status(code, message="error"):
    return lambda request: httpx.Response(code, json={"error": {"message": message, "type": "x", "code": "x"}})


def raises(error_class):
    def handler(request):
        raise error_class("boom", request=request)
    return handler


class AnswerServiceTest(unittest.TestCase):
    def setUp(self):
        # 清掉开发者本机的 KB_* 配置；环境恢复后再重新加载模块（清理按注册的相反顺序执行）
        self.addCleanup(importlib.reload, ans)
        self.enterContext(mock.patch.dict(os.environ))
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        os.environ["DEEPSEEK_API_KEY"] = "sk-test-not-real"
        importlib.reload(ans)

        self.enterContext(bm25_only())
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

        self.requests = []
        self.handlers = []
        self.client_kwargs = {}
        real_client = openai.OpenAI

        def transport(request):
            self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                                  "body": json.loads(request.content)})
            return (self.handlers.pop(0) if len(self.handlers) > 1 else self.handlers[0])(request)

        def client(**kwargs):
            self.client_kwargs = {k: v for k, v in kwargs.items() if k != "api_key"}
            http_client = openai.DefaultHttpxClient(transport=httpx.MockTransport(transport))
            return real_client(**kwargs, http_client=http_client)

        self.enterContext(mock.patch.object(openai, "OpenAI", client))

    def ask(self, *handlers, chunks=(REL, REL2), question="报销多久提交"):
        self.requests.clear()
        self.handlers = list(handlers)
        return ans.generate_answer(question, list(chunks))

    # ---- 正常调用 ----
    def test_request_shape(self):
        answer = self.ask(ok(GOOD))
        self.assertEqual(answer["conclusion"], "十个工作日内提交。")
        self.assertEqual(answer["cited_chunks"], ["hr.md|片段 1"])

        request = self.requests[0]
        body = request["body"]
        self.assertEqual(request["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(request["headers"].get("authorization"), "Bearer sk-test-not-real")
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["max_tokens"], 4096)
        system, user = body["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("json", system["content"])  # DeepSeek 的 JSON 模式要求提示词里出现 json 和示例
        self.assertIn('"cited_chunks": [1]', system["content"])
        self.assertIn("来源：hr.md", user["content"])
        self.assertEqual(self.client_kwargs,
                         {"base_url": "https://api.deepseek.com", "timeout": 60.0, "max_retries": 1})

    def test_only_relevant_chunks_reach_the_model(self):
        payload = {"conclusion": "十个工作日内。", "cited_chunks": [1, 1, 7]}
        answer = self.ask(ok(json.dumps(payload, ensure_ascii=False)), chunks=(REL, IRR))
        prompt = self.requests[0]["body"]["messages"][1]["content"]
        self.assertIn("十个工作日", prompt)
        self.assertNotIn("AI 工具使用规范", prompt)
        self.assertEqual(answer["cited_chunks"], ["hr.md|片段 1"])  # 重复和越界的编号被丢掉

    def test_nothing_relevant_answers_not_found_without_calling_the_model(self):
        answer = self.ask(ok(GOOD), chunks=(IRR,))
        self.assertIn("未找到", answer["conclusion"])
        self.assertEqual(answer["cited_chunks"], [])
        self.assertEqual(self.requests, [])

    def test_lenient_parsing(self):
        answer = self.ask(ok(json.dumps({"conclusion": "可以。", "cited_chunks": ["2", True, 9, 2]})))
        self.assertEqual((answer["evidence"], answer["next_step"]), ("", ""))
        self.assertEqual(answer["cited_chunks"], ["hr.md|片段 2"])

    # ---- 空内容重试 ----
    def test_blank_content_is_retried_once(self):
        answer = self.ask(ok("   "), ok(GOOD))
        self.assertEqual(answer["conclusion"], "十个工作日内提交。")
        self.assertEqual(len(self.requests), 2)

    def test_blank_content_twice_falls_back(self):
        answer = self.ask(ok(""), ok(""))
        self.assertIn("空内容", answer["conclusion"])
        self.assertEqual(len(self.requests), 2)

    # ---- 各种失败都退回本地摘要，并给出看得懂的原因 ----
    def test_failures_fall_back_with_a_reason(self):
        cases = [
            ("finish length", ok('{"conclusion": "半', "length"), "截断"),
            ("finish content_filter", ok("", "content_filter"), "审核拦截"),
            ("finish insufficient_system_resource", ok("", "insufficient_system_resource"), "资源不足"),
            ("finish aborted", ok("", "aborted"), "资源不足"),
            ("non-JSON text", ok("好的，答案是十天"), "不是有效的 JSON"),
            ("JSON without conclusion", ok('{"evidence": "x"}'), "缺少结论"),
            ("JSON array", ok("[1, 2]"), "缺少结论"),
            ("401", status(401), "API Key 无效"),
            ("402", status(402), "余额不足"),
            ("403", status(403), "无权调用"),
            ("404", status(404), "不存在"),
            ("400", status(400, "Invalid request body format"), "请求参数有误：Invalid request body format"),
            ("422", status(422, "max_tokens is too large"), "请求参数有误：max_tokens is too large"),
            ("429", status(429), "太频繁"),
            ("500", status(500), "HTTP 500"),
            ("503", status(503), "服务繁忙"),
            ("timeout", raises(httpx.ReadTimeout), "超过 60 秒"),
            ("connection error", raises(httpx.ConnectError), "连不上 DeepSeek"),
        ]
        for label, handler, expected in cases:
            with self.subTest(label):
                conclusion = self.ask(handler)["conclusion"]
                self.assertTrue(conclusion.startswith("（大模型暂不可用"), conclusion)
                self.assertIn(expected, conclusion)
                self.assertNotIn("sk-test", conclusion)

    def test_unexpected_error_shows_generic_reason(self):
        with mock.patch.object(ans, "_format_context", side_effect=KeyError("secret-internal-detail")):
            conclusion = self.ask(ok(GOOD))["conclusion"]
        self.assertIn("未预期的错误", conclusion)
        self.assertNotIn("secret-internal", conclusion)

    # ---- 配置 ----
    def test_env_switches(self):
        os.environ.update({"KB_THINKING": "1", "KB_MODEL": "deepseek-v4-pro", "KB_BASE_URL": "https://example.test/v1"})
        importlib.reload(ans)
        self.ask(ok(GOOD))
        request = self.requests[0]
        self.assertEqual(request["body"]["thinking"], {"type": "enabled"})
        self.assertEqual(request["body"]["max_tokens"], 32000)
        self.assertEqual(request["body"]["model"], "deepseek-v4-pro")
        self.assertEqual(request["url"], "https://example.test/v1/chat/completions")

    def test_llm_enabled(self):
        cases = [({"DEEPSEEK_API_KEY": "k"}, True), ({}, False),
                 ({"DEEPSEEK_API_KEY": "k", "KB_FORCE_MOCK": "1"}, False), ({"ANTHROPIC_API_KEY": "k"}, False)]
        for env, expected in cases:
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                self.assertIs(ans._llm_enabled(), expected)

    def test_without_key_uses_local_summary_of_relevant_chunks(self):
        os.environ.pop("DEEPSEEK_API_KEY")
        answer = self.ask(ok(GOOD), chunks=(REL, IRR))
        self.assertEqual(answer["cited_chunks"], ["hr.md|片段 1"])
        self.assertEqual(self.requests, [])


class MarkdownExportTest(unittest.TestCase):
    def test_export_marks_cited_chunks_and_sources(self):
        answer = {"conclusion": "x", "evidence": "y", "next_step": "z", "cited_chunks": ["hr.md|片段 1"]}
        md = ans.build_markdown_answer("报销多久提交", answer, [REL, IRR])
        self.assertIn("### 引用片段 1（被回答引用）", md)
        self.assertIn("### 引用片段 2\n", md)
        self.assertIn("- 来源文档：hr.md", md)
        self.assertIn("- 来源文档：ai.md", md)


if __name__ == "__main__":
    unittest.main()
