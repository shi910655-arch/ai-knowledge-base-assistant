import html
from datetime import datetime

import streamlit as st

from services import embedding_service
from services.document_service import (
    read_uploaded_file,
    split_text_into_chunks,
)
from services.retrieval_service import is_relevant, retrieve_top_k
from services.answer_service import build_markdown_answer, chunk_key, generate_answer
from services.answer_service import MODEL as ANSWER_MODEL, _llm_enabled

# 每个浏览器会话只保留最近这么多条问答，不落盘、不与其他访问者共享
HISTORY_LIMIT = 10


st.set_page_config(
    page_title="AI企业知识库问答助手",
    page_icon="🧠",
    layout="wide",
)


# 视觉风格参照 IELTS-study：浅色 / 深色两套配色（颜色在 .streamlit/config.toml），
# 白色大圆角卡片、胶囊按钮、左侧分组导航。这里的自定义样式用 light-dark() 跟着主题切换。
st.markdown(
    """
    <style>
    :root {
        --kb-surface: light-dark(#ffffff, #222730);
        --kb-surface-2: light-dark(#f3f6fa, #2a313d);
        --kb-surface-3: light-dark(#e4eaf3, #353e4c);
        --kb-text: light-dark(#182233, #f5f7fb);
        --kb-muted: light-dark(#4a566b, #aeb9ca);
        --kb-border: light-dark(#ced6e3, #3d4654);
        --kb-accent: light-dark(#3b557f, #b1c7ef);
        --kb-accent-soft: light-dark(#e0e9f8, #2c3b55);
        --kb-button: light-dark(#283d60, #c2d3f4);
        --kb-button-text: light-dark(#ffffff, #182640);
        --kb-hl-strong: light-dark(#6b81a6, #93a9d0);
        --kb-good: light-dark(#1f7a46, #8fd3a4);
        --kb-warn: light-dark(#8a5a00, #e7c47c);
        --kb-shadow: light-dark(#20304b0d, #080a1040);
        --kb-radius: 24px;
    }

    [data-testid="stMainBlockContainer"], .block-container {
        max-width: 1200px;
        padding: 2.6rem 2.4rem 3rem;
    }

    /* ---------- 页头 */
    .kb-hero h1 {
        font-size: clamp(30px, 4vw, 40px); font-weight: 670; letter-spacing: -.04em;
        line-height: 1.12; margin: 0 0 10px; padding: 0;
    }
    .kb-hero p { color: var(--kb-muted); margin: 0 0 22px; max-width: 760px; line-height: 1.7; }

    /* ---------- 卡片：带 key 的 st.container(border=True)，key 以 card_ 开头 */
    [class*="st-key-card_"] {
        background: var(--kb-surface);
        border: 1px solid var(--kb-border) !important;
        border-radius: var(--kb-radius) !important;
        padding: 24px 26px 22px !important;
        box-shadow: 0 1px 2px var(--kb-shadow);
    }
    .kb-card-h { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin-bottom: 4px; }
    .kb-card-h .t { font-size: 19px; font-weight: 650; line-height: 1.4; letter-spacing: -.01em; }
    .kb-card-h .s { color: var(--kb-muted); font-size: 13px; }
    .kb-sub { color: var(--kb-muted); font-size: 13px; margin: 2px 0 6px; }

    /* 资料统计：大号数字 + 单位 */
    .kb-stats { display: flex; gap: 34px; flex-wrap: wrap; margin: 6px 0 4px; }
    .kb-stat b {
        font-size: 30px; font-weight: 700; letter-spacing: -.03em;
        font-variant-numeric: tabular-nums; line-height: 1.1;
    }
    .kb-stat span { color: var(--kb-muted); font-size: 13px; margin-left: 4px; }

    /* 空状态：虚线框 */
    .kb-empty {
        padding: 26px 16px; border: 1px dashed var(--kb-border); border-radius: 14px;
        color: var(--kb-muted); text-align: center; font-size: 14px; line-height: 1.7;
    }

    /* ---------- 回答 */
    .kb-pills { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 12px; }
    .kb-pill {
        display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px;
        border-radius: 999px; font-size: 12px; font-weight: 600;
        background: var(--kb-surface-2); color: var(--kb-muted);
    }
    .kb-pill.good { background: color-mix(in srgb, var(--kb-good) 14%, transparent); color: var(--kb-good); }
    .kb-pill.warn { background: color-mix(in srgb, var(--kb-warn) 16%, transparent); color: var(--kb-warn); }
    .kb-conclusion { font-size: 17px; line-height: 1.75; font-weight: 500; margin: 0 0 14px; }
    .kb-note {
        padding: 11px 14px; margin: 0 0 10px; border: 1px solid var(--kb-border);
        border-inline-start: 3px solid var(--kb-hl-strong); border-radius: 10px;
        background: var(--kb-surface); overflow-wrap: anywhere;
    }
    .kb-note h4 {
        margin: 0 0 4px; padding: 0; font-size: 12px; font-weight: 650;
        color: var(--kb-muted); letter-spacing: .04em;
    }
    .kb-note p { margin: 0; line-height: 1.7; font-size: 14.5px; }
    .kb-section-h { display: flex; align-items: baseline; gap: 10px; margin: 22px 0 10px; }
    .kb-section-h h4 { font-size: 16px; margin: 0; padding: 0; }
    .kb-section-h span { color: var(--kb-muted); font-size: 12px; }

    /* ---------- 原生控件 */
    [data-testid="stBaseButton-primary"] { font-weight: 650; }
    [data-testid="stBaseButton-primary"]:not(:disabled) { color: var(--kb-button-text) !important; }
    [data-testid="stBaseButton-secondary"] { background: var(--kb-surface); }
    [data-testid="stFileUploaderDropzone"] {
        background: var(--kb-surface-2); border: 1px dashed var(--kb-border); border-radius: 14px;
    }
    [data-testid="stFileChips"] { max-height: 190px !important; }  /* 默认只露出两行文件，多了要在框里滚动 */
    [data-testid="stExpander"] details {
        border-color: var(--kb-border); border-radius: 14px; background: var(--kb-surface);
    }
    [data-testid="stExpander"] summary:hover { background: var(--kb-surface-2); }

    /* ---------- 侧边栏：分组卡片，和 IELTS-study 的左侧导航一致 */
    [data-testid="stSidebar"] { min-width: 272px !important; max-width: 272px !important; }
    [data-testid="stSidebarUserContent"] { padding: 6px 14px 20px; }
    .kb-brand { display: flex; align-items: center; gap: 10px; margin: 0 0 16px; font-weight: 650; letter-spacing: .02em; }
    .kb-mark {
        display: grid; place-items: center; width: 34px; height: 34px; flex: none;
        border-radius: 999px; background: var(--kb-accent-soft); color: var(--kb-accent);
        font-size: 16px; line-height: 1;
    }
    .kb-status {
        padding: 14px 16px; margin: 0 0 14px; border-radius: 18px;
        background: light-dark(#283d60, #2c3b55); color: #fff;
        box-shadow: 0 8px 24px light-dark(#20304b24, #0006);
    }
    .kb-status-label { font-size: 11.5px; opacity: .75; letter-spacing: .04em; }
    .kb-status-main { font-size: 15px; font-weight: 650; margin: 2px 0 8px; }
    .kb-status-row { font-size: 12px; opacity: .85; line-height: 1.6; }
    .kb-group {
        padding: 10px 6px 8px; margin: 0 0 12px; border: 1px solid var(--kb-border);
        border-radius: 18px; background: light-dark(#eef2f7, #181b22);
    }
    .kb-group-title {
        display: flex; align-items: center; gap: 6px; padding: 0 10px 6px;
        color: var(--kb-muted); font-size: 11.5px; font-weight: 600; letter-spacing: .06em;
    }
    .kb-dot { width: 6px; height: 6px; border-radius: 99px; background: #4f7fd9; }
    .kb-dot.amber { background: #e9a23b; }
    .kb-doc {
        display: flex; align-items: center; gap: 9px; padding: 6px 10px; border-radius: 10px;
        font-size: 13px; line-height: 1.35;
    }
    .kb-doc:hover { background: var(--kb-surface); }
    .kb-doc i { font-style: normal; color: var(--kb-muted); }
    .kb-doc span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
    .kb-doc em { font-style: normal; color: var(--kb-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
    .kb-recent { padding: 7px 10px; border-radius: 12px; }
    .kb-recent:hover { background: var(--kb-surface); }
    .kb-recent summary {
        cursor: pointer; list-style: none; font-size: 13px; line-height: 1.4;
        display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
    }
    .kb-recent summary::-webkit-details-marker { display: none; }
    .kb-recent .meta { color: var(--kb-muted); font-size: 11px; margin-top: 2px; }
    .kb-recent .body { color: var(--kb-muted); font-size: 12.5px; line-height: 1.6; margin-top: 6px; }
    .kb-side-empty { padding: 2px 10px 4px; color: var(--kb-muted); font-size: 12.5px; }
    .kb-foot { color: var(--kb-muted); font-size: 12px; line-height: 1.6; padding: 4px 4px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def html_text(text: str) -> str:
    """把文档内容、模型输出或文件名转成可安全拼进 HTML 的文本。

    先转义 < > & 等字符，防止被当成 HTML 标签渲染；再把换行换成 <br>，
    否则内容里的空行会提前结束 HTML 块，后半段排版错乱。
    """
    return html.escape(str(text)).replace("\n", "<br>")


def card_header(title: str, subtitle: str = "") -> None:
    sub = f'<span class="s">{subtitle}</span>' if subtitle else ""
    st.markdown(f'<div class="kb-card-h"><span class="t">{title}</span>{sub}</div>', unsafe_allow_html=True)


def render_note(title: str, content: str) -> None:
    st.markdown(
        f'<div class="kb-note"><h4>{title}</h4><p>{html_text(content)}</p></div>',
        unsafe_allow_html=True,
    )


for key, default in (
    ("document_text", ""),
    ("chunks", []),
    ("doc_stats", None),
    ("retrieved_chunks", []),
    ("answer", None),
    ("question", ""),
    ("history", []),
):
    if key not in st.session_state:
        st.session_state[key] = default


st.markdown(
    """
    <div class="kb-hero">
        <h1>知识库问答</h1>
        <p>上传公司制度、项目文档或培训资料，用自己的话提问。回答只依据这些资料并标明出处，资料里没有的会直接说找不到。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

input_col, output_col = st.columns([0.92, 1.08], gap="large")

with input_col:
    with st.container(border=True, key="card_docs"):
        card_header("资料", "TXT、MD、PDF、DOCX，可多选")
        uploaded_files = st.file_uploader(
            "上传文档",
            type=["txt", "md", "pdf", "docx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            help="可一次选择多个公司制度、项目说明、培训资料等文档，跨文档统一检索。",
        )

        # 用「文件名+大小」做签名，仅在上传集合变化时重新解析，避免每次交互重复切分。
        # 文件被全部移除时签名变为空列表，同样会走到这里，把旧知识片段清掉。
        signature = [(f.name, f.size) for f in uploaded_files]
        if signature != st.session_state.get("upload_signature", []):
            st.session_state.upload_signature = signature
            st.session_state.answer = None
            st.session_state.retrieved_chunks = []

            all_chunks = []
            docs = []
            failed = []      # 解析出错的文件（损坏、加密等）
            empty = []       # 解析成功但没有文字的文件（如扫描版 PDF）
            for uploaded_file in uploaded_files:
                try:
                    text = read_uploaded_file(uploaded_file)
                except Exception as error:
                    failed.append(f"{uploaded_file.name}（{type(error).__name__}）")
                    continue
                if not text.strip():
                    empty.append(uploaded_file.name)
                    continue
                doc_chunks = split_text_into_chunks(text)
                for chunk in doc_chunks:
                    chunk["source"] = uploaded_file.name  # 标记片段来源文档
                all_chunks.extend(doc_chunks)
                docs.append({"name": uploaded_file.name, "chars": len(text), "chunks": len(doc_chunks)})

            st.session_state.chunks = all_chunks
            if docs:
                st.session_state.doc_stats = {
                    "docs": docs,
                    "char_count": sum(d["chars"] for d in docs),
                    "chunk_count": len(all_chunks),
                }
                st.toast(f"已解析 {len(docs)} 个文档，共切出 {len(all_chunks)} 个知识片段。")
            else:
                st.session_state.doc_stats = None

            if failed:
                st.warning("以下文件无法解析，已跳过（可能已损坏或加密）：" + "、".join(failed))
            if empty:
                st.warning(
                    "以下文件没有读到文字，已跳过（扫描版 PDF 需要先做 OCR）：" + "、".join(empty)
                )

        if st.session_state.doc_stats:
            stats = st.session_state.doc_stats
            st.markdown(
                f"""
                <div class="kb-stats">
                    <div class="kb-stat"><b>{len(stats["docs"])}</b><span>份文档</span></div>
                    <div class="kb-stat"><b>{stats["char_count"]:,}</b><span>字</span></div>
                    <div class="kb-stat"><b>{stats["chunk_count"]}</b><span>个知识片段</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("预览知识片段"):
                for chunk in st.session_state.chunks[:5]:
                    source = chunk.get("source", "")
                    st.markdown(f"**{chunk['chunk_id']}**" + (f" · {source}" if source else ""))
                    st.text(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))

    with st.container(border=True, key="card_ask"):
        card_header("提问")
        question = st.text_area(
            "问题",
            placeholder="例如：出差回来报销有时间限制吗？",
            height=110,
            label_visibility="collapsed",
        )

        if st.button(
            "检索资料并生成回答",
            type="primary",
            width="stretch",
            disabled=not bool(st.session_state.chunks),
        ):
            st.session_state.question = question.strip()
            retrieved_chunks = retrieve_top_k(question, st.session_state.chunks, top_k=3)
            answer = generate_answer(question, retrieved_chunks)

            st.session_state.retrieved_chunks = retrieved_chunks
            st.session_state.answer = answer

            # 历史只存在当前会话里：部署后多人访问时，彼此看不到对方的问题和答案
            st.session_state.history.insert(
                0,
                {
                    "question": question.strip(),
                    "conclusion": answer.get("conclusion", ""),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
            del st.session_state.history[HISTORY_LIMIT:]

        if not st.session_state.chunks:
            st.markdown('<div class="kb-sub">先在上面上传资料，再提问。</div>', unsafe_allow_html=True)

with output_col:
    with st.container(border=True, key="card_answer"):
        card_header("回答", "只依据上传的资料")

        if st.session_state.answer:
            answer = st.session_state.answer
            chunks = st.session_state.retrieved_chunks
            cited = set(answer.get("cited_chunks", []))

            if answer.get("conclusion", "").startswith("（大模型暂不可用"):
                pill = '<span class="kb-pill warn">大模型暂不可用，以下是本地检索摘要</span>'
            elif cited:
                pill = f'<span class="kb-pill good">引用了 {len(cited)} 段原文</span>'
            else:
                pill = '<span class="kb-pill">资料里没有找到依据</span>'
            st.markdown(
                f'<div class="kb-pills">{pill}</div>'
                f'<div class="kb-conclusion">{html_text(answer.get("conclusion", ""))}</div>',
                unsafe_allow_html=True,
            )
            if answer.get("evidence"):
                render_note("依据", answer["evidence"])
            if answer.get("next_step"):
                render_note("建议下一步", answer["next_step"])

            st.download_button(
                "导出 Markdown",
                data=build_markdown_answer(st.session_state.question, answer, chunks),
                file_name="knowledge_base_answer.md",
                mime="text/markdown",
            )

            vector_reason = embedding_service.unavailable_reason()
            mode = f"只用了关键词匹配：{vector_reason}" if vector_reason else "关键词 + 语义混合检索"
            st.markdown(
                f'<div class="kb-section-h"><h4>检索到的片段</h4><span>{len(chunks)} 段 · {html_text(mode)}</span></div>',
                unsafe_allow_html=True,
            )
            for index, chunk in enumerate(chunks, start=1):
                if chunk_key(chunk) in cited:
                    mark = ":green-badge[已引用] "
                elif not is_relevant(chunk):
                    mark = ":gray-badge[相关度不足] "
                else:
                    mark = ""
                source = chunk.get("source", "")
                title = f"{mark}片段 {index}" + (f" · {source}" if source else "")
                title += f" · {chunk.get('chunk_id', '')} · 相关度 {float(chunk.get('score', 0)):.2f}"
                with st.expander(title):
                    st.text(chunk.get("text", ""))
        else:
            st.markdown(
                '<div class="kb-empty">上传资料并提问后，这里会显示回答、依据，<br>以及检索到的原文片段。</div>',
                unsafe_allow_html=True,
            )


with st.sidebar:
    if _llm_enabled():
        engine, engine_note = "DeepSeek", f"模型：{ANSWER_MODEL}"
    else:
        engine, engine_note = "本地检索摘要", "设置 DEEPSEEK_API_KEY 后改用 DeepSeek 生成回答"
    vector_reason = embedding_service.unavailable_reason()
    retrieval = f"只用关键词（{vector_reason}）" if vector_reason else "关键词 + 语义混合"

    docs = (st.session_state.doc_stats or {}).get("docs", [])
    if docs:
        doc_rows = "".join(
            f'<div class="kb-doc" title="{html_text(d["name"])}"><i>▤</i><span>{html_text(d["name"])}</span>'
            f'<em>{d["chunks"]} 段</em></div>'
            for d in docs
        )
    else:
        doc_rows = '<div class="kb-side-empty">还没有上传资料</div>'

    history = st.session_state.history
    if history:
        recent_rows = "".join(
            f'<details class="kb-recent"><summary>{html_text(item.get("question") or "未命名问题")}</summary>'
            f'<div class="meta">{html_text(item.get("created_at", ""))}</div>'
            f'<div class="body">{html_text(item.get("conclusion", ""))}</div></details>'
            for item in history[:5]
        )
    else:
        recent_rows = '<div class="kb-side-empty">还没有提问（只保存在当前会话里）</div>'

    st.markdown(
        f"""
        <div class="kb-brand"><span class="kb-mark">◎</span>AI 知识库助手</div>
        <div class="kb-status">
            <div class="kb-status-label">回答引擎</div>
            <div class="kb-status-main">{html_text(engine)}</div>
            <div class="kb-status-row">{html_text(engine_note)}</div>
            <div class="kb-status-row">检索：{html_text(retrieval)}</div>
        </div>
        <div class="kb-group">
            <div class="kb-group-title"><i class="kb-dot"></i>知识库</div>
            {doc_rows}
        </div>
        <div class="kb-group">
            <div class="kb-group-title"><i class="kb-dot amber"></i>最近问答</div>
            {recent_rows}
        </div>
        <div class="kb-foot">资料在本机解析和检索；使用 DeepSeek 时，只把相关片段发给它。问答记录只保存在当前浏览器会话里，刷新页面后清空。</div>
        """,
        unsafe_allow_html=True,
    )
