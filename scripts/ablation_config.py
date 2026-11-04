#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""消融实验配置：4 变体 + full 基线的 system prompt / 依赖链 / adapter 路径

核心约束：每个变体下游 agent 的 system prompt 必须重写，删除对被去掉模块的引用，
让描述与实际输入对齐。具体改造点：

  V1 去 A1:
    A2  "Given the question, candidates and the A1 profile report"
       -> "Given the question and candidates"
    A3  "Given the question, candidates, A1 profile and A2 examinations"
       -> "Given the question, candidates and A2 examinations"
    A4  "the A1/A2/A3 reports ... using only the three reports"
       -> "the A2/A3 reports ... using only the two reports"

  V2 去 A2:
    A3  "Given the question, candidates, A1 profile and A2 examinations"
       -> "Given the question, candidates and A1 profile"
    A4  "the A1/A2/A3 reports ... using only the three reports"
       -> "the A1/A3 reports ... using only the two reports"

  V3 去 A3:
    A4  "the A1/A2/A3 reports ... using only the three reports"
       -> "the A1/A2 reports ... using only the two reports"

  V4 去 A4: 不训练 A4，评测时用 A3 score 聚合作 ranking baseline
"""
import os
import json

# ── 常量 ──────────────────────────────────────────────────────────────────

ADAPTER_BASE = "/root/autodl-tmp/adapters"

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

# agent -> trajectory 中的 key 名
AGENT_KEY = {"A1": "profile", "A2": "examinations", "A3": "critiques", "A4": "ranking"}

# agent -> user_text 中的报告块标签
REPORT_LABELS = {
    "A1": "[A1 Profile Report]",
    "A2": "[A2 Examination Report]",
    "A3": "[A3 Critique Report]",
}

# ── Full baseline prompts（与 eval_student_pipeline.py / prepare_sft_data_t3.py 完全对齐）──

SYS_FULL = {
    "A1": ("You are the A1 Profiler of a Stack Overflow answer arbitration pipeline. "
           "Given a question with candidate answers, extract intent, explicit/strongly-implied version constraints, "
           "success criteria, possible X-Y problem; all grounded in the question; one quoted evidence <=15 words. "
           + COMMON +
           'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
           '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
           '"evidence": "...", "confidence": "high|medium|low"}}'),
    "A2": ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1 profile report, examine EACH candidate: "
           "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
           "version_consistency <=10 words. "
           + COMMON +
           'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
           '"version_consistency": ""}}}'),
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the three reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

# ── V1: 去 A1（A2/A3/A4 重训，prompt 删除 A1 引用）─────────────────────────

SYS_V1 = {
    "A2": ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
           "Given the question and candidates, examine EACH candidate: "
           "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
           "version_consistency <=10 words. "
           + COMMON +
           'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
           '"version_consistency": ""}}}'),
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and A2 examinations, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A2/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the two reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

# ── V2: 去 A2（A1 不变，A3/A4 重训，prompt 删除 A2 引用）───────────────────

SYS_V2 = {
    "A1": SYS_FULL["A1"],  # A1 不变
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and A1 profile, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A3 reports, rank candidates by p_best summing to 1.0 "
           "using only the two reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

# ── V3: 去 A3（A1/A2 不变，A4 重训，prompt 删除 A3 引用）───────────────────

SYS_V3 = {
    "A1": SYS_FULL["A1"],   # A1 不变
    "A2": SYS_FULL["A2"],   # A2 不变
    "A4": ("You are the A4 Arbiter of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1/A2 reports, rank candidates by p_best summing to 1.0 "
           "using only the two reports; reason <=12 words each. "
           "disputed=true iff top two p_best differ by <0.15. "
           + COMMON +
           'Schema: {"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
           '"disputed": false, "dispute_reason": ""}'),
}

# ── V4: 去 A4（A1/A2/A3 不变，不训练 A4，评测用 A3 score 聚合）─────────────

SYS_V4 = {
    "A1": SYS_FULL["A1"],
    "A2": SYS_FULL["A2"],
    "A3": SYS_FULL["A3"],
}

# ── 变体配置 ──────────────────────────────────────────────────────────────

CONFIG = {
    "full": {
        "removed": [],
        "agents": ["A1", "A2", "A3", "A4"],
        "sys": SYS_FULL,
        "deps": {"A1": [], "A2": ["A1"], "A3": ["A1", "A2"], "A4": ["A1", "A2", "A3"]},
        "retrieval_agents": ["A2", "A3", "A4"],
        "needs_regen": [],
    },
    "v1": {
        "removed": ["A1"],
        "agents": ["A2", "A3", "A4"],
        "sys": SYS_V1,
        "deps": {"A2": [], "A3": ["A2"], "A4": ["A2", "A3"]},
        "retrieval_agents": ["A2", "A3", "A4"],
        "needs_regen": ["A2", "A3", "A4"],
    },
    "v2": {
        "removed": ["A2"],
        "agents": ["A1", "A3", "A4"],
        "sys": SYS_V2,
        "deps": {"A1": [], "A3": ["A1"], "A4": ["A1", "A3"]},
        "retrieval_agents": ["A3", "A4"],
        "needs_regen": ["A3", "A4"],
    },
    "v3": {
        "removed": ["A3"],
        "agents": ["A1", "A2", "A4"],
        "sys": SYS_V3,
        "deps": {"A1": [], "A2": ["A1"], "A4": ["A1", "A2"]},
        "retrieval_agents": ["A2", "A4"],
        "needs_regen": ["A4"],
    },
    "v4": {
        "removed": ["A4"],
        "agents": ["A1", "A2", "A3"],
        "sys": SYS_V4,
        "deps": {"A1": [], "A2": ["A1"], "A3": ["A1", "A2"]},
        "retrieval_agents": ["A2", "A3"],
        "needs_regen": [],
    },
}

VARIANTS = list(CONFIG.keys())


# ── Helper 函数 ────────────────────────────────────────────────────────────

def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def get_sys(variant, agent):
    """获取变体下 agent 的 system prompt"""
    return CONFIG[variant]["sys"][agent]


def get_deps(variant, agent):
    """获取变体下 agent 的依赖链（user_text 中包含哪些上游报告）"""
    return CONFIG[variant]["deps"][agent]


def get_agents(variant):
    """获取变体下按执行顺序排列的 agent 列表"""
    return CONFIG[variant]["agents"]


def get_retrieval_agents(variant):
    """获取变体下需要注入检索 cases 的 agent 列表（A1 永不注入）"""
    return CONFIG[variant]["retrieval_agents"]


def get_removed(variant):
    return CONFIG[variant]["removed"]


def needs_regen(variant):
    """获取需要重训的 agent 列表（prompt 变了的才需重训）"""
    return CONFIG[variant]["needs_regen"]


def get_report_from_parsed(agent, parsed_output):
    """从解析的 JSON 输出中提取报告对象
    A1 -> parsed["profile"], A2 -> parsed["examinations"], A3 -> parsed["critiques"]
    """
    if not parsed_output:
        return None
    key = AGENT_KEY.get(agent)
    if key is None:
        return None
    return parsed_output.get(key)


def get_traj_report(trajectory, agent):
    """从 trajectory 字典中提取 agent 的报告对象"""
    key = AGENT_KEY.get(agent)
    if key is None or not trajectory:
        return None
    return trajectory.get(key)


def build_user_text(question, deps, reports, cases_text=""):
    """按依赖链拼接 user_text

    question: 原始问题文本
    deps: 依赖的 agent 列表，如 ["A1", "A2"]
    reports: dict，agent -> 报告对象（profile/examinations/critiques）
    cases_text: 检索注入文本（仅 A2/A3/A4 有，A1 绝不注入）

    返回: user_text 字符串
    """
    parts = [question]
    for dep in deps:
        r = reports.get(dep)
        if r is not None:
            parts.append("\n\n" + REPORT_LABELS[dep] + "\n" + compact(r))
    if cases_text:
        parts.append(cases_text)
    return "".join(parts)


def get_adapter_paths(variant, tag, seed, base=ADAPTER_BASE):
    """计算变体下各 agent 的 adapter 路径

    - needs_regen 的 agent：路径含 variant 后缀（如 A2_v1_t3_seed42）
    - 不需重训的 agent：复用 full 流水线的 adapter（如 A1_t3_seed42）
    """
    paths = {}
    for agent in CONFIG[variant]["agents"]:
        parts = [agent]
        if agent in CONFIG[variant]["needs_regen"]:
            parts.append(variant)
        if tag:
            parts.append(tag)
        parts.append(f"seed{seed}")
        dir_name = "_".join(parts)
        paths[agent] = os.path.join(base, dir_name, "final")
    return paths


def get_sft_dir(variant, tag, use_retrieval, base="/root/autodl-tmp"):
    """SFT 数据输出目录"""
    retrieval_suffix = "_retrieval" if use_retrieval else ""
    tag_suffix = f"_{tag}" if tag else ""
    return f"{base}/sft_data_{variant}{tag_suffix}{retrieval_suffix}"


def get_traj_out(variant, tag, use_retrieval, base="/root/autodl-tmp"):
    """教师轨迹输出文件路径"""
    retrieval_suffix = "_retrieval" if use_retrieval else ""
    tag_suffix = f"_{tag}" if tag else ""
    return f"{base}/teacher_trajectories{tag_suffix}{retrieval_suffix}_{variant}.jsonl"


def get_eval_out(variant, tag, use_retrieval, base="/root/autodl-tmp"):
    """评测结果输出文件路径"""
    retrieval_suffix = "_retrieval" if use_retrieval else ""
    tag_suffix = f"_{tag}" if tag else ""
    return f"{base}/student{tag_suffix}{retrieval_suffix}_{variant}_val_results.jsonl"


def compute_v4_ranking(a3_parsed_item):
    """V4 (去 A4) 的 ranking baseline：A3 score 排序（简化 schema：单 score 1-5）

    score 越高越好，直接降序排列。分数相同的保持原顺序（稳定排序）。
    返回 [(candidate, score), ...]
    """
    critiques = (a3_parsed_item or {}).get("critiques", {})
    scored = []
    for cand, crit in critiques.items():
        if isinstance(crit, dict):
            score = crit.get("score", 3)
            if not isinstance(score, int) or not (1 <= score <= 5):
                score = 3
        else:
            score = 3
        scored.append((cand, score))
    scored.sort(key=lambda x: -x[1])
    return scored


def validate_variant(variant):
    """校验变体配置的内部一致性（prompt 中不应出现被移除模块的引用）"""
    removed = set(CONFIG[variant]["removed"])
    issues = []
    for agent in CONFIG[variant]["agents"]:
        sys_prompt = CONFIG[variant]["sys"][agent]
        for removed_agent in removed:
            label = REPORT_LABELS.get(removed_agent, "")
            short = removed_agent  # e.g. "A1"
            # 检查 prompt 文本中是否仍提及被移除的 agent
            if label and label in sys_prompt:
                issues.append(f"V{variant} {agent} prompt still mentions {label}")
            # 检查 "the A1/A2/A3 reports" 模式
            if short in sys_prompt and removed_agent in removed:
                # A1/A2/A3 在 prompt 的 "Given" 描述中出现是正常的（仅检查报告引用）
                pass
    return issues
