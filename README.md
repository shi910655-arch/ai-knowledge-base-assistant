# AI企业知识库问答助手

[![测试](https://github.com/shi910655-arch/ai-knowledge-base-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/shi910655-arch/ai-knowledge-base-assistant/actions/workflows/tests.yml)

一个面向企业内部资料查询、制度问答和文档检索场景的轻量化 AI 应用。

项目把「上传资料 → 文本切分 → **混合检索** → **大模型生成** → 来源展示」的知识库问答流程工具化，完整落地了 RAG（检索增强生成）的核心链路，并做了相关度门槛与优雅降级，兼顾效果与可演示性。

> **稳定演示优先**：配置 `DEEPSEEK_API_KEY` 即用 DeepSeek 大模型生成；未配置或调用失败时自动回退本地 Mock 回答，保证任何环境下都能跑、能演示。

## 功能列表

- 支持**同时上传多个** TXT / MD / PDF / DOCX 文档，跨文档统一检索，引用标明来源
- 自动解析并按结构切分为知识片段（Word 标题样式会转成层级面包屑，支持中文「标题 1」样式；Word 表格逐行转成「表头：值」文本；TXT/MD 自动识别 UTF-8（含 BOM）、UTF-16、GBK 编码）
- **混合检索**：BM25（字面）+ bge 向量（语义）加权召回 Top-K 相关片段
- **真实大模型生成**：把检索片段（注明来源文档）作为上下文传给 DeepSeek，生成「简要结论 / 依据摘要 / 建议下一步」并标出引用了哪些片段；无 API Key 或调用失败时回退 Mock
- **相关度门槛防幻觉**：检索不到足够相关的内容时，直接回答「文档中未找到相关内容」，不编造依据
- 展示引用来源片段与相关分数，便于人工复核；标出哪些片段被回答引用、哪些因相关度不足未作为依据（只有过了门槛的片段才会交给大模型）
- 支持最近 10 条问答历史（只保存在当前浏览器会话中，不写入磁盘；部署后多人访问时互相看不到）
- 支持导出当前问答结果为 Markdown 文件
- 文件损坏、加密或没有文字（扫描版 PDF）时跳过并提示，不影响其他文件

## 检索与生成流程

```text
问题
 ├─ BM25 打分（jieba 分词 + 停用词过滤 + IDF 加权）───┐
 └─ 向量打分（bge-small-zh 余弦相似度，理解语义）──────┤
                                                    ├─ 归一化加权融合（字面 0.4 / 语义 0.6）→ Top-K
                                                    │
 相关度门槛判断（语义≥0.40 或 BM25 明显命中）
   ├─ 不相关 → 回「未找到相关内容」（防幻觉，省调用）
   └─ 相关   → 片段作为上下文 → DeepSeek 生成结构化回答
                                  └─（无 Key / 失败）→ 回退 Mock
```

- **为什么混合检索**：BM25 保证关键词精确命中，向量检索能召回「换了说法」的内容（如「报销」≈「费用申请」），二者互补是工业界主流做法。
- **为什么有门槛**：真正的 RAG 要能判断「文档里根本没有答案」，而不是硬把最相似的片段当证据——这是防幻觉的关键。

## 技术栈

- Python / Streamlit
- 文档解析：pypdf（PDF）、python-docx（Word）
- 检索：jieba 分词、rank_bm25、sentence-transformers（`BAAI/bge-small-zh-v1.5`）、numpy
- 生成：DeepSeek API（`deepseek-flash`，通过 OpenAI 官方 SDK 调用；JSON 输出 + 引用片段编号，返回后校验字段）
- 历史与导出：会话内历史（`st.session_state`）、Markdown 导出

## 项目结构

```text
ai-knowledge-base-assistant/
├─ app.py
├─ requirements.in            # 直接依赖（版本下限）
├─ requirements.txt           # 由 requirements.in 生成的锁定版本，安装用这个
├─ README.md
├─ services/
│  ├─ document_service.py     # 文档解析与切分
│  ├─ retrieval_service.py    # BM25 + 向量混合检索、相关度门槛
│  ├─ embedding_service.py    # bge 本地向量模型（懒加载 + 缓存 + 降级）
│  └─ answer_service.py       # 真实大模型生成 + Mock 回退
├─ eval/
│  ├─ eval_set.json           # 检索评测用例（问题→期望关键词/来源）
│  └─ evaluate.py             # 评测脚本，算命中率与拒答准确率
├─ tests/                     # 自动化测试（unittest，不联网、不调用付费 API）
├─ .github/workflows/tests.yml # 推送和 PR 时自动跑测试
└─ sample_docs/                # 5 份虚构的公司制度，供演示和评测
   ├─ company_ai_policy.md
   ├─ hr_reimbursement_policy.md
   ├─ employee_handbook.md
   ├─ it_security_policy.md
   └─ procurement_policy.md
```

## 运行方式

需要 Python 3.12 或更高版本。安装依赖（`requirements.txt` 锁定了全部依赖的具体版本，装出来的环境和测试时一致）：

```bash
pip install -r requirements.txt
```

升级依赖时改 `requirements.in`，再用 [uv](https://docs.astral.sh/uv/) 重新生成锁定文件：

```bash
uv pip compile requirements.in --universal --python-version 3.12 -o requirements.txt
```

> 首次运行会自动下载 bge 向量模型（约 100MB）。`sentence-transformers` 依赖 PyTorch，包较大；因已做降级处理，资源受限时也可只跑 BM25 + Mock。模型下载或加载失败（如访问不了 Hugging Face）时，检索自动退回纯 BM25，页面会在引用来源上方注明；下载卡住不动时可以设置 `HF_HUB_DISABLE_XET=1` 改用普通 HTTP 下载；国内网络也可设置 `HF_ENDPOINT` 指向可用的镜像。

启动项目：

```bash
streamlit run app.py
```

### 环境变量（可选）

| 变量 | 作用 |
|---|---|
| `DEEPSEEK_API_KEY` | 设置后启用 DeepSeek 生成；不设则用 Mock 演示（在 platform.deepseek.com 创建） |
| `KB_MODEL` | 覆盖默认模型（默认 `deepseek-flash`；也可用 `deepseek-v4-pro`） |
| `KB_THINKING=1` | 打开 DeepSeek 的思考模式（默认关闭：依据现成片段作答不需要深度推理，思考的 token 也按输出计费） |
| `KB_BASE_URL` | 接口地址（默认 `https://api.deepseek.com`；也可换成其他兼容 OpenAI 格式的服务） |
| `KB_TIMEOUT` | 单次请求超时秒数（默认 60） |
| `KB_FORCE_MOCK=1` | 强制使用 Mock，便于离线演示 |

大模型调用失败时（Key 无效、余额不足、限流、超时、断网、回答被截断或被审核拦截），页面会说明原因并回退到本地检索摘要，详细错误只写入日志。

## 如何测试

### 自动化测试

```bash
python -m unittest -v
```

覆盖文档解析（编码识别、Word 表格与标题样式）、BM25 打分与相关度门槛、向量模型加载失败时的降级、DeepSeek 调用（用真实 SDK 加模拟的 HTTP 层，覆盖各种报错和结束原因）、页面流程（Streamlit AppTest：坏文件提示、HTML 转义、引用标记、会话历史），以及检索评测的回归阈值。测试全程不联网、不调用付费 API，也不受本机是否下载了向量模型影响。每次推送到 main 或提 PR 时，GitHub Actions 会自动运行。

### 手动体验

1. 页面上传 `sample_docs/company_ai_policy.md`
2. 输入相关问题，例如：`使用 AI 工具时哪些敏感信息不能上传？`
3. 点击「检索资料并生成回答」，查看回答、依据摘要和引用片段
4. 试试领域外问题（如「今天上证指数涨了吗？」），验证「未找到相关内容」的防幻觉行为
5. 点击 Markdown 导出按钮

## 检索评测

用 `eval/eval_set.json` 里的用例量化检索效果，把「看着还行」变成可复现的数字：

```bash
python eval/evaluate.py
```

评测集包含 5 份示例文档（切出 16 个片段）和 40 条用例，分四类：

| 类型 | 条数 | 考察什么 |
|---|---|---|
| 原词 | 12 | 问题和文档用词一致，基础检索能力 |
| 换说法 | 16 | 换了说法、字面重合少，考验语义检索 |
| 无答案-同主题 | 8 | 和文档同主题但文档里没有答案，考验防幻觉（最难） |
| 无关 | 4 | 和文档无关的问题 |

指标：能回答的问题看 **Top-1 / Top-3 命中率**、**来源路由命中率**（Top-1 是否来自正确文档）和**门槛放行率**（没被误判为「未找到」）；不该回答的问题看**拒答准确率**。

纯 BM25 模式（未安装 sentence-transformers）下的结果：

| 类型 | Top-1 | Top-3 | 来源路由 | 门槛放行 / 拒答 |
|---|---|---|---|---|
| 原词 | 100% | 100% | 100% | 放行 100% |
| 换说法 | 62% | 81% | 81% | 放行 94% |
| 无答案-同主题 | – | – | – | 拒答 12% |
| 无关 | – | – | – | 拒答 100% |

BM25 + 向量混合检索模式下的结果：

| 类型 | Top-1 | Top-3 | 来源路由 | 门槛放行 / 拒答 |
|---|---|---|---|---|
| 原词 | 100% | 100% | 100% | 放行 100% |
| 换说法 | 69% | 94% | 81% | 放行 100% |
| 无答案-同主题 | – | – | – | 拒答 0% |
| 无关 | – | – | – | 拒答 100% |

向量检索主要改善「换说法」：前三名命中率从 81% 升到 94%，16 条全部放行。

「无答案-同主题」两种模式都基本拒不掉，这是相关度门槛本身的局限：门槛只能判断片段和问题是不是同一个话题，判断不了片段里有没有答案。这 8 个问题和文档的语义相似度在 0.44～0.64 之间，与能回答的问题（0.39～0.81）完全重叠，把门槛调高到能拒掉它们，会同时误拒一半能回答的问题。所以这类问题要靠大模型按系统提示回答「文档中未找到相关依据」；门槛负责挡住无关问题（相似度最高 0.33，门槛 0.40），两者分工。

> 相关度门槛（`VECTOR_RELEVANCE_MIN`、`BM25_RELEVANCE_MIN`）是可调旋钮：调高更保守（少误答、可能漏答），调低更激进。调参时建议另留一部分用例不参与调参，避免对评测集过拟合。

## 项目亮点

- 完整落地 RAG 链路：切分 → 混合检索 → 大模型生成 → 引用展示
- **混合检索**兼顾字面与语义，检索质量优于单一关键词匹配
- **相关度门槛**从源头防幻觉，无依据不作答
- **优雅降级**：真实大模型 ↔ 本地 Mock 自动切换，演示稳定、便于在线部署
- UI 采用企业知识库控制台风格，代码分层清晰

## 后续规划

- 扫描版 PDF 的 OCR 识别（当前仅支持文本型 PDF）
- 扩充评测集规模，加入更多边界用例持续回归
- Prompt 模板管理、用户权限与知识库分组

## 与 AI 应用开发岗位的匹配点

- 能将企业内部资料检索需求转化为可运行的 RAG 工具
- 掌握混合检索、向量语义匹配、相关度门槛防幻觉等 RAG 核心工程点
- 会用官方 SDK 接入大模型并做结构化输出与优雅降级
- 能完成轻量化 AI 工具搭建、在线演示与文档沉淀
