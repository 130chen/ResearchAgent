from __future__ import annotations

import re

from backend.research_agent.config import settings
from backend.research_agent.context.models import QueryRewriteResponse, QueryRewriteVariant
from backend.research_agent.rag.text import compact_text, dedupe_preserve_order
from backend.research_agent.rag.vector_store import tokenize


TITLE_QUERY_RE = re.compile(r"[《“\"]([^》”\"]+)[》”\"]")
LOOKUP_TERMS = ("谁", "作者", "第一作者", "通讯作者", "年份", "哪一年", "单位", "机构", "在哪里")
MEMORY_INTENT_TERMS = ("刚才", "之前", "前面", "上面", "记忆", "记住", "历史", "对话", "上一轮", "上次")
CONCEPT_OVERVIEW_TERMS = (
    "讲一讲",
    "讲讲",
    "介绍一下",
    "介绍",
    "概述",
    "解释一下",
    "解释",
    "说说",
    "科普",
    "是什么",
    "定义",
    "原理",
)
MEMORY_STOP_TERMS = {
    "请",
    "帮",
    "我",
    "一下",
    "讲",
    "讲讲",
    "一讲",
    "介绍",
    "概述",
    "解释",
    "说说",
    "科普",
    "什么",
    "是什么",
    "这个",
    "那个",
    "如何",
    "怎么",
}


def quoted_title(text: str) -> str:
    match = TITLE_QUERY_RE.search(text)
    return match.group(1).strip() if match else ""


def is_lookup_query(text: str) -> bool:
    return any(term in text for term in LOOKUP_TERMS)


def has_any_term(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def is_memory_intent_query(text: str) -> bool:
    return has_any_term(text, MEMORY_INTENT_TERMS)


def is_concept_overview_query(text: str) -> bool:
    return has_any_term(text, CONCEPT_OVERVIEW_TERMS) and not is_lookup_query(text)


def concept_overview_search_query(query: str) -> str:
    subject = quoted_title(query) or query
    subject = re.sub(r"^(请|帮我|帮忙|麻烦)?\s*", "", subject).strip()
    for term in CONCEPT_OVERVIEW_TERMS:
        subject = subject.replace(term, " ")
    subject = compact_text(re.sub(r"\s+", " ", subject), 80).strip(" ，。！？?、")
    return f"{subject or query} 定义 原理 应用".strip()


def memory_query_terms(query: str) -> list[str]:
    candidates = list(tokenize(query)) + list(tokenize(concept_overview_search_query(query)))
    for piece in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_./+-]{2,}", query):
        cleaned = piece
        for term in CONCEPT_OVERVIEW_TERMS:
            cleaned = cleaned.replace(term, "")
        if cleaned:
            candidates.append(cleaned)
            if re.fullmatch(r"[\u4e00-\u9fff]+", cleaned):
                for size in (2, 3, 4):
                    candidates.extend(cleaned[index : index + size] for index in range(0, max(len(cleaned) - size + 1, 0)))
    terms: list[str] = []
    for term in candidates:
        normalized = term.strip().lower()
        if len(normalized) < 2 or normalized in MEMORY_STOP_TERMS:
            continue
        if normalized not in terms:
            terms.append(normalized)
    return terms[:24]


def memory_line_score(query: str, line: str) -> float:
    terms = memory_query_terms(query)
    if not terms:
        return 0.0
    lowered = line.lower()
    line_tokens = set(tokenize(line))
    score = 0.0
    for term in terms:
        if term in lowered:
            score += 1.0
        elif term in line_tokens:
            score += 0.7
    return score


def focused_memory_observation_text(bundle, query: str, *, limit: int = 6) -> tuple[str, int]:
    sections = [
        ("Working Memory", bundle.working_lines),
        ("Episodic Memory", bundle.episodic_lines),
        ("Semantic Memory", bundle.semantic_lines),
    ]
    scored: list[tuple[float, int, str, str]] = []
    order = 0
    for section, lines in sections:
        for line in lines:
            order += 1
            score = memory_line_score(query, line)
            if score > 0:
                scored.append((score, order, section, line))
    if not scored and is_memory_intent_query(query):
        for section, lines in sections:
            for line in lines:
                order += 1
                if line.strip():
                    scored.append((0.1, order, section, line))
                if len(scored) >= limit:
                    break
            if len(scored) >= limit:
                break
    if not scored:
        return f"没有找到与“{compact_text(query, 80)}”直接相关的项目记忆。", 0
    selected = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
    grouped: dict[str, list[str]] = {}
    for _, _, section, line in selected:
        grouped.setdefault(section, []).append(line)
    lines: list[str] = []
    for section, _ in sections:
        if section not in grouped:
            continue
        lines.append(f"### Relevant {section}")
        lines.extend(grouped[section])
    return "\n".join(lines), len(selected)


def planned_search_queries(
    query: str,
    subject: str,
    *,
    todo_description: str = "",
    broaden: bool = False,
) -> list[str]:
    focus = quoted_title(query) or compact_text(subject, 96)
    normalized_query = compact_text(re.sub(r"[《》“”\"'，。！？?、]", " ", query), 96)
    suffixes = ["作者", "标题页", "摘要"] if is_lookup_query(query) else ["关键概念", "结论 依据", "摘要"]
    if broaden:
        suffixes = dedupe_preserve_order(suffixes + ["第一页", "全文", "介绍"])
    return dedupe_preserve_order(
        [
            query,
            focus,
            normalized_query,
            *(f"{focus} {suffix}" for suffix in suffixes),
            todo_description,
        ]
    )


def infer_query_rewrite_intent(query: str) -> str:
    lowered = query.lower()
    if is_lookup_query(query):
        return "lookup"
    if any(term in query for term in ("两类", "分类", "分别", "分为哪")) or any(term in lowered for term in ("types of", "categories")):
        return "taxonomy"
    if any(term in query for term in ("低信噪比", "低 SNR", "鲁棒", "优势", "稳", "噪声", "信道变化")) or any(
        term in lowered for term in ("snr", "noisy channel", "robust")
    ):
        return "robustness"
    if any(term in query for term in ("省带宽", "少传", "少发", "冗余比特", "压缩", "开销", "省流", "保持意思", "保持理解")):
        return "compression"
    if any(term in query for term in ("对比", "比较", "区别", "差异", "取舍")):
        return "comparison"
    if any(term in query for term in ("趋势", "未来", "发展", "挑战", "机会", "方向")):
        return "trend"
    if any(term in query for term in ("架构", "系统", "模块", "流程", "pipeline", "链路")):
        return "architecture"
    if any(term in query for term in ("选型", "为什么选", "模型", "方法", "算法", "技术")):
        return "technology_choice"
    if any(term in query for term in ("评估", "指标", "benchmark", "实验", "效果")):
        return "evaluation"
    if any(term in lowered for term in ("security", "privacy")) or any(term in query for term in ("安全", "隐私", "可信", "攻击")):
        return "safety"
    if is_concept_overview_query(query):
        return "concept_overview"
    return "general"


def normalize_standalone_query(query: str, subject: str) -> str:
    focus = quoted_title(query) or compact_text(subject, 120)
    normalized = re.sub(r"[《》“”\"'，。！？?、]", " ", query)
    normalized = compact_text(re.sub(r"\s+", " ", normalized), 160)
    if any(term in query for term in ("它", "这个", "该方法", "这篇", "上述", "前面")) and focus and focus not in normalized:
        return compact_text(f"{focus} {normalized}", 180)
    if focus and len(normalized) < 18 and focus not in normalized:
        return compact_text(f"{focus} {normalized}", 180)
    return normalized or query


def semantic_communication_expansion(text: str, intent: str) -> list[str]:
    lowered = text.lower()
    semantic_related = (
        "语义" in text
        or "semantic" in lowered
        or "deepsc" in lowered
        or "r-deepsc" in lowered
        or "switchac" in lowered
        or "dib" in lowered
        or "ddib" in lowered
        or "snr" in lowered
        or "sentence similarity" in lowered
        or "superimposed pilot" in lowered
        or "selective retransmission" in lowered
        or "6g" in lowered
        or "通信" in text
        or "车联网" in text
        or "高速" in text
        or "比特" in text
        or "少传" in text
        or "理解" in text
        or "信噪比" in text
        or "任务导向" in text
    )
    if not semantic_related:
        return []
    priority_terms: list[str] = []
    if "r-deepsc" in lowered or "semantic noise" in lowered or "语义噪声" in text:
        priority_terms.extend(["R-DeepSC", "literal semantic noise", "adversarial semantic noise"])
        if intent != "taxonomy":
            priority_terms.extend(["calibrated self-attention", "adversarial training"])
    if (
        ("deepsc" in lowered and "r-deepsc" not in lowered)
        or "sentence similarity" in lowered
        or "低信噪比" in text
        or "句子意思" in text
    ):
        priority_terms.extend(["DeepSC", "sentence similarity", "Transformer", "低SNR", "语义相似度", "句子语义"])
    if "deepsc-st" in lowered or "语音" in text:
        priority_terms.extend(["DeepSC-ST", "语音识别", "语音合成", "语义特征", "文本恢复", "音频恢复"])
    if "任务导向" in text or "task-oriented" in lowered or "边缘" in text or "dib" in lowered or "ddib" in lowered:
        priority_terms.extend(["任务导向语义通信", "边缘推理", "information bottleneck", "DIB", "DDIB", "rate-relevance tradeoff"])
    if "selective retransmission" in lowered or "重传" in text:
        priority_terms.extend(["selective retransmission", "选择性重传", "多设备语义通信", "错误语义片段", "边缘推理"])
    if "superimposed pilot" in lowered or "pilot" in lowered or "导频" in text:
        priority_terms.extend(["superimposed pilot", "叠加导频", "高速移动", "信道估计", "多普勒频移"])
    if "switchac" in lowered or "文本和音频" in text or "动态信道" in text:
        priority_terms.extend(["SwitchAC-SIP", "动态信道", "文本语义", "音频语义", "带宽动态分配"])
    if any(term in text for term in ("压缩", "省流", "频谱", "带宽", "开销", "少传", "理解", "比特")):
        priority_terms.extend(["语义压缩", "冗余比特", "恢复意义", "语义相似度", "传输开销", "频谱效率"])
    terms = [
        "语义通信",
        "语义编码",
        "语义解码",
        "任务导向",
        "知识库",
        "信道状态",
    ]
    if intent == "architecture":
        terms.extend(["端到端架构", "语义编码器", "语义解码器", "信道编码", "反馈闭环", "边缘部署"])
    elif intent == "technology_choice":
        terms.extend(["Transformer", "知识图谱", "多模态模型", "端侧推理", "轻量化模型", "鲁棒训练"])
    elif intent == "trend":
        terms.extend(["6G", "多模态语义通信", "边缘智能", "标准化", "安全隐私", "语义原生网络"])
    elif intent == "evaluation":
        terms.extend(["语义相似度", "任务成功率", "频谱效率", "压缩率", "QoE", "鲁棒性"])
    elif intent == "safety":
        terms.extend(["隐私保护", "对抗攻击", "可信语义", "鲁棒性", "安全编码"])
    elif intent == "comparison":
        terms.extend(["比特传输", "香农通信", "语义层", "任务成功率", "端到端优化"])
    if any(term in text for term in ("高速", "车联网", "移动", "高铁", "无人机")):
        terms.extend(["高速移动", "多普勒频移", "快速衰落", "信道时变", "低时延", "鲁棒性"])
    if any(term in text for term in ("多模态", "图像", "语音", "文本", "视频")):
        terms.extend(["跨模态对齐", "图像语义", "语音语义", "文本语义", "多模态融合"])
    if any(term in text for term in ("压缩", "省流", "频谱", "带宽", "开销")):
        terms.extend(["语义压缩", "冗余比特", "传输开销", "频谱效率", "低比特率"])
    if (
        ("deepsc" in lowered and "r-deepsc" not in lowered)
        or "sentence similarity" in lowered
        or "低信噪比" in text
        or "句子意思" in text
    ):
        terms.extend(["DeepSC", "sentence similarity", "Transformer", "低SNR", "语义相似度", "句子语义"])
    if "r-deepsc" in lowered or "semantic noise" in lowered or "语义噪声" in text:
        terms.extend(["R-DeepSC", "literal semantic noise", "adversarial semantic noise"])
        if intent != "taxonomy":
            terms.extend(["calibrated self-attention", "adversarial training"])
    if "deepsc-st" in lowered or "语音" in text:
        terms.extend(["DeepSC-ST", "语音识别", "语音合成", "语义特征", "文本恢复", "音频恢复"])
    if "任务导向" in text or "task-oriented" in lowered or "边缘" in text or "dib" in lowered or "ddib" in lowered:
        terms.extend(["任务导向语义通信", "边缘推理", "information bottleneck", "DIB", "DDIB", "rate-relevance tradeoff"])
    if "selective retransmission" in lowered or "重传" in text:
        terms.extend(["selective retransmission", "选择性重传", "多设备语义通信", "错误语义片段", "边缘推理"])
    if "superimposed pilot" in lowered or "pilot" in lowered or "导频" in text:
        terms.extend(["superimposed pilot", "叠加导频", "高速移动", "信道估计", "多普勒频移"])
    if "switchac" in lowered or "文本和音频" in text or "动态信道" in text:
        terms.extend(["SwitchAC-SIP", "动态信道", "文本语义", "音频语义", "带宽动态分配"])
    return dedupe_preserve_order(priority_terms + terms)


def step_back_query(query: str, subject: str, intent: str) -> str:
    focus = quoted_title(query) or compact_text(subject, 100) or compact_text(query, 100)
    if intent == "lookup":
        return compact_text(f"{focus} 标题页 作者 年份 机构 元数据", 180)
    if intent == "taxonomy":
        return compact_text(f"{focus} 有哪些类型 分类 定义 区别 代表机制", 180)
    if intent == "robustness":
        return compact_text(f"{focus} 如何在低SNR noisy channel 快速变化信道下保持语义相似度和任务鲁棒性", 180)
    if intent == "compression":
        return compact_text(f"{focus} 如何减少冗余比特 传输开销和带宽占用 同时保持恢复意义和任务准确率", 180)
    if intent == "architecture":
        return compact_text(f"{focus} 系统架构由哪些模块组成 如何形成端到端语义传输闭环", 180)
    if intent == "technology_choice":
        return compact_text(f"{focus} 技术选型需要在模型能力 鲁棒性 延迟 成本 可部署性之间如何取舍", 180)
    if intent == "trend":
        return compact_text(f"{focus} 面向未来6G和智能网络的发展趋势 挑战 标准化 应用方向", 180)
    if intent == "evaluation":
        return compact_text(f"{focus} 应如何评价语义保持 任务效果 通信效率 鲁棒性和用户体验", 180)
    if intent == "comparison":
        return compact_text(f"{focus} 与传统比特通信相比 在目标 表征 评价指标和系统优化上有什么差异", 180)
    if intent == "safety":
        return compact_text(f"{focus} 在隐私 安全 可信 对抗鲁棒性方面需要解决哪些核心问题", 180)
    return compact_text(f"{focus} 背后的核心概念 原理 适用场景和局限是什么", 180)


def hyde_document_query(query: str, subject: str, intent: str) -> str:
    focus = quoted_title(query) or compact_text(subject, 100) or compact_text(query, 100)
    lowered = f"{query} {subject}".lower()
    expansions = " ".join(semantic_communication_expansion(f"{query} {subject}", intent)[:10])
    if intent == "lookup":
        return compact_text(f"{focus} 的标题页通常包含作者、机构、年份、摘要和关键词，可用于定位精确事实。", 240)
    if intent == "taxonomy":
        return compact_text(f"{focus} 的回答应定位分类定义、类别差异、代表机制和适用条件，而不是泛化到无关趋势。", 240)
    if intent == "robustness":
        if "r-deepsc" in lowered or "semantic noise" in lowered or "语义噪声" in query:
            return compact_text(
                f"{focus} 通过 calibrated self-attention、语义置信度校准和 adversarial training 抵抗 literal semantic noise 与 adversarial semantic noise，提升鲁棒性。",
                260,
            )
        return compact_text(
            f"{focus} 的关键是利用语义编码、上下文表示、低SNR鲁棒训练和信道感知机制，在 noisy channel 下优先保持句子语义和任务效果。",
            260,
        )
    if intent == "compression":
        return compact_text(
            f"{focus} 通过语义压缩、冗余比特过滤、information bottleneck 和任务相关特征传输降低开销，同时让接收端恢复意义并保持推理准确率。",
            260,
        )
    if intent == "architecture":
        return compact_text(
            f"{focus} 的架构通常包括语义编码器、语义解码器、知识库、信道编码、反馈闭环和任务评价模块。{expansions}",
            260,
        )
    if intent == "technology_choice":
        return compact_text(
            f"{focus} 的技术选型需要比较 Transformer、知识图谱、多模态模型、轻量化端侧推理和鲁棒训练。{expansions}",
            260,
        )
    if intent == "trend":
        return compact_text(
            f"{focus} 的未来趋势包括6G语义原生网络、多模态融合、边缘智能、标准化、安全隐私和可解释评估。{expansions}",
            260,
        )
    if intent == "evaluation":
        return compact_text(
            f"{focus} 的评估需要同时关注语义相似度、任务成功率、频谱效率、压缩率、QoE、低时延和鲁棒性。{expansions}",
            260,
        )
    if intent == "comparison":
        return compact_text(
            f"{focus} 强调传输含义和任务效果，区别于传统通信只优化比特级可靠性和吞吐量。{expansions}",
            260,
        )
    return compact_text(f"{focus} 涉及定义、原理、系统挑战、应用场景、评价指标和未来方向。{expansions}", 260)


def lexical_keyword_query(query: str, subject: str, intent: str) -> str:
    tokens = tokenize(f"{subject} {query}")
    expansions = semantic_communication_expansion(f"{query} {subject}", intent)
    keywords = dedupe_preserve_order([*tokens, *expansions])
    return compact_text(" ".join(keywords[:18]), 220)


def add_query_rewrite_variant(
    variants: list[QueryRewriteVariant],
    seen: set[str],
    *,
    strategy: str,
    query: str,
    weight: float,
    rationale: str,
) -> None:
    normalized = compact_text(re.sub(r"\s+", " ", query), 260)
    if not normalized:
        return
    key = normalized.lower()
    if key in seen:
        return
    seen.add(key)
    variants.append(
        QueryRewriteVariant(
            strategy=strategy,
            query=normalized,
            weight=weight,
            rationale=rationale,
        )
    )


def build_query_rewrite(
    query: str,
    subject: str,
    *,
    todo_description: str = "",
    broaden: bool = False,
) -> QueryRewriteResponse:
    if not settings.query_rewrite_enabled:
        variants = [
            QueryRewriteVariant(strategy="baseline", query=item, weight=1.0, rationale="legacy planned search query")
            for item in planned_search_queries(query, subject, todo_description=todo_description, broaden=broaden)[
                : settings.query_rewrite_max_queries
            ]
        ]
        return QueryRewriteResponse(
            original_query=query,
            standalone_query=query,
            intent="baseline",
            subject=subject,
            variants=variants,
            generated_by="legacy_planned_queries",
        )

    intent = infer_query_rewrite_intent(query)
    standalone = normalize_standalone_query(query, subject)
    variants: list[QueryRewriteVariant] = []
    seen: set[str] = set()
    for item in planned_search_queries(query, subject, todo_description=todo_description, broaden=broaden):
        add_query_rewrite_variant(
            variants,
            seen,
            strategy="baseline_expansion",
            query=item,
            weight=1.0,
            rationale="retain legacy planned_search_queries for recall safety",
        )
    add_query_rewrite_variant(
        variants,
        seen,
        strategy="standalone",
        query=standalone,
        weight=0.98,
        rationale="resolve short follow-up or pronoun-heavy query into a standalone search query",
    )
    if settings.query_rewrite_step_back_enabled:
        add_query_rewrite_variant(
            variants,
            seen,
            strategy="step_back",
            query=step_back_query(query, subject, intent),
            weight=0.56,
            rationale="retrieve higher-level principles and architecture context",
        )
    add_query_rewrite_variant(
        variants,
        seen,
        strategy="lexical_domain_expansion",
        query=lexical_keyword_query(query, subject, intent),
        weight=0.68,
        rationale="combine lexical keywords with domain expansion terms for sparse retrieval",
    )
    if settings.query_rewrite_hyde_enabled and intent not in {"lookup", "taxonomy"}:
        add_query_rewrite_variant(
            variants,
            seen,
            strategy="hyde",
            query=hyde_document_query(query, subject, intent),
            weight=0.54,
            rationale="HyDE-style hypothetical answer document for dense retrieval",
        )
    ordered = sorted(enumerate(variants), key=lambda item: (-item[1].weight, item[0]))
    selected = [variant for _, variant in ordered[: max(settings.query_rewrite_max_queries, 1)]]
    return QueryRewriteResponse(
        original_query=query,
        standalone_query=standalone,
        intent=intent,
        subject=subject,
        variants=selected,
        generated_by="deterministic_hybrid_rewrite",
    )


def query_rewrite_search_queries(rewrite: QueryRewriteResponse) -> list[str]:
    return dedupe_preserve_order([variant.query for variant in rewrite.variants])[: max(settings.query_rewrite_max_queries, 1)]


def query_rewrite_weight_map(rewrite: QueryRewriteResponse) -> dict[str, float]:
    return {variant.query: variant.weight for variant in rewrite.variants}

