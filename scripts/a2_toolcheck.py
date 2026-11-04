# -*- coding: utf-8 -*-
"""Tool-grounded A2 — deterministic static verification core.

设计原则(精度优先, 宁缺毋滥):
- 只报告有确定性工具输出支撑的缺陷; 片段不完整/语言不确定 -> unverifiable, 绝不猜
- 每条 finding 必须带: tool / line / message / evidence(块内逐字源码行)
- 模块无法导入 = 无法验证, 绝不是 API 不存在
- 语义对错、运行时行为不在工具能力范围内

CLI:
  python a2_toolcheck.py --payloads val_payloads.jsonl \
      --out tool_cache_val.jsonl [--limit N] [--workers 8]

输出每条: {"QuestionId": int, "candidates": {letter: candidate_analysis}}
"""
import argparse
import ast as pyast
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------- 候选与代码块

CAND_RE = re.compile(r"^\[Candidate ([A-Z])\]\s*$", re.M)
FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
TAG_RE = re.compile(r"^Tags:\s*(.*)$", re.M)


def question_tags(user):
    m = TAG_RE.search(user)
    if not m:
        return []
    return [t.lower() for t in re.findall(r"<([^>]+)>", m.group(1))]


def split_candidates(user):
    """-> [(letter, text)]; 候选正文截止到下一个 [Candidate X]。"""
    marks = [(m.start(), m.end(), m.group(1)) for m in CAND_RE.finditer(user)]
    out = []
    for i, (s, e, letter) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(user)
        out.append((letter, user[e:end]))
    return out


def extract_blocks(text):
    """-> [(info_string, code)]，仅 fenced 块（v1 不处理 4 空格缩进块）。"""
    return [(info.strip().lower(), code) for info, code in FENCE_RE.findall(text)]


# ---------------------------------------------------------------- 语言识别

INFO_MAP = {
    "py": "python", "python": "python", "python3": "python",
    "js": "javascript", "javascript": "javascript", "node": "javascript", "jsx": "jsx",
    "ts": "typescript", "typescript": "typescript", "tsx": "tsx",
    "c++": "cpp", "cpp": "cpp", "cxx": "cpp", "cc": "cpp",
    "c": "c", "c#": "csharp", "csharp": "csharp", "cs": "csharp",
    "java": "java", "go": "go", "golang": "go", "rs": "rust", "rust": "rust",
    "r": "r", "sql": "sql", "pgsql": "sql", "tsql": "sql", "mysql": "sql",
    "html": "html", "xml": "html", "css": "css", "php": "php",
    "bash": "shell", "sh": "shell", "shell": "shell", "zsh": "shell",
    "json": "json", "yaml": "yaml", "yml": "yaml",
    "kotlin": "kotlin", "swift": "swift", "dart": "dart", "vba": "vba", "vb": "vba",
    "powershell": "powershell", "ps1": "powershell", "pwsh": "powershell",
    "dockerfile": "dockerfile", "docker": "dockerfile",
    "pascal": "st_pascal", "st": "st_pascal",
    "vue": "vue", "svelte": "vue",
    "cshtml": "razor", "razor": "razor",
}

# 硬标记：接近一义的语言特征；按优先级仲裁，跨语言误命中由否决规则处理
HARD = {
    "php": [r"<\?php", r"=>\s*Array\b", r"(?m)^\s*\[\d+\]\s*=>", r"\$\w+\s*->",
            r"\bglobal\s+\$\w+", r"\$\w+\s*\.=", r"\b(add_filter|add_action|do_shortcode)\s*\(",
            r"(?m)^\s*\$\w+\s*=\s*\[", r"(?m)^\s*\d+\s*=>",
            r"::\s*\$?\w+", r"\barray_map\s*\(", r"(?im)^\s*use\s+App\\",
            r"\$\w+\s*=\s*\$\w+\[",
            r"\)\s*use\s*\(\s*\$", r"\b(array_reduce|array_filter|in_array)\s*\(",
            r"(?m)\bfn\s*\([^)]*\)\s*=>"],
    "r": [r"\blibrary\s*\([^)]*\)\s*$", r"[^=]<-%?", r"%>%", r"\bdata\.frame\s*\(",
          r"\bggplot\s*\(", r"\bfacet_\w+", r":=", r"[^|]\|>\s*\S",
          r"\b(seq_len|seq_along)\s*\(", r"\bdata\.table\s*\(",
          r"\b(shinyApp|fluidPage|reactive)\s*\(", r"=\s*\\\(", r"\bSys\.sleep\b",
          r"\btags\$",
          r"(?m)^\s*#\s*library\s*\(", r"\bdplyr::", r"\bmutate\s*\(",
          r"\b(tibble|read\.csv|aes)\b", r"\bgeom_\w+\s*\(", r"\bstr_detect\s*\(",
          r"(?m)^\s*>\s+\S", r"\bsapply\s*\(",
          r"\brbindlist\b", r"(?m)\blapply\s*\(\s*\d+\s*:",
          r"(?m)^\s*by\s*=\s*\w", r"(?<![\w.])\.N\b"],
    "python": [
        r"(?m)^\s*def\s+\w+\s*\(",
        r"(?m)^\s*class\s+\w+\s*[\(:]",
        r"(?m)^\s*from\s+[\w.]+\s+import\s",
        r"(?m)^\s*import\s+[\w.]+(\s+as\s+\w+)?\s*$",
        r"(?m)^\s*(if|elif|while|for|with|try|except|finally)\b[^\n]*:\s*(#.*)?$",
        r"(?m)^\s*@(staticmethod|classmethod|property|dataclass|app\.route|\w+\.\w+)\b",
        r"\bself\b", r"\belif\b", r"\braise\s+\w+",
        r"\b(isinstance|hasattr|getattr)\s*\(", r"\blambda\s+[^:]+:",
        r"(?m)^\s*print\s*\(",
    ],
    "java": [
        r"\bpublic\s+(class|interface|enum)\b", r"System\.out\.print",
        r"void\s+main\s*\(\s*String", r"(?m)^\s*import\s+java\.",
        r"\bnew\s+ArrayList\s*[<(]", r"\bprivate\s+(final\s+)?\w+\s+\w+\s*;",
        # 弱信号：需 >=2 个同时出现才算（见 detect_lang 的 JAVA_STRONG 门控）
        r"\w\s*\[\s+[A-Za-z_]\w*\s*\]", r"\.get[A-Z]\w*\(\)\s*;",
        r"(?m)^\s*(?:final\s+)?[A-Z]\w+(?:<[^>]+>)?\s+\w+\s*=\s*new\s+",
        r"(?m)^\s*(?:final|abstract)\s+class\s+\w+",
        r"\bclass\s+\w+[^\n]*\bimplements\b",
    ],
    "csharp": [
        r"\busing\s+System\b", r"Console\.(Write|Read)", r"(?m)^\s*namespace\s+[\w.]+",
        r"\bpublic\s+(partial\s+)?(class|static\s+void\s+Main)\b",
        r"\.\w+Async\s*\(", r"\.Add\w+\([^)]*=>", r"\[(Http(Get|Post|Put|Delete)|Serializable)\]",
        r"(?m)^\s*(public|private|protected|internal|static)(\s+[\w<>\[\],?]+){1,4}\s+\w+\s*\(",
        r"\bFunc<", r"\bparams\s+\w+", r"\bPath\.Combine\b", r"\.Any\(\)",
        r"\bcatch\s*\(\s*\w", r"\bfrom\s+\w+\s+in\b[\s\S]{0,120}?\bselect\b",
        r"\block\s*\(\s*\w+\s*\)\s*\{", r"\.(?:Where|Select|OrderBy)\(",
        r"\busing\s+(System|Microsoft)\b", r"\(\s*ref\s+\w+",
        r"\bwhere\s+\w+\s*:\s*\w+", r"\bWebApplication\.\w+",
        r"(?m)^\s*(public|private|protected|internal|static)(\s+[\w<>\[\],?]+){1,4}\s+"
        r"\w+(?:<[^){]{0,40}>)?\s*\(",
        r"\bResults\.(Ok|Json|BadRequest|NotFound)\b", r"\.Map(Get|Post|Put|Delete)\(",
        r"\bIntPtr\b", r"\bMarshal\.\w+", r"\bnuint\b",
        r"(?m)^\s*\w+\s+\w+\s*\([^)]*\bnint\b",
        r"(?m)^\s*public\s+(sealed\s+)?record\b",
        r"(?m)^\s*(?:public\s+|internal\s+|private\s+|protected\s+)?sealed\s+class\b",
        r"\{\s*get;\s*(?:set|init);", r"\brequired\s+\w+\s+\w+\s*\{",
        r"\bout\s+var\s+\w+", r"\bnew\s+object\[\]", r"\bnull!\b",
        r"\bBindingFlags\b", r"\.GetMethod\(", r"\bXDocument\b",
        r"\(\s*string\s*\)\s*\w", r"(?m)^\s*join\s+\w+\s+in\b",
        r"\bselect\s+new\b",
        r"(?m)^\s*(?:private|public|protected|internal)\s+"
        r"(?:const|static|readonly)(?:\s+\w+){1,3}\s+\w+\s*=",
        r"\bAttributeUsage\b", r"\[ObservableProperty\]",
        r"(?m)^\s*public\s+[\w.<>\[\]]+\s+\w+\s*=>",
        r"(?m)^\s*partial\s+void\s+On\w+Changed\b",
        r"(?m)=>\s*new\s*$",
    ],
    "cpp": [
        r"#include\s*[<\"]", r"\bstd::", r"\bcout\s*<<", r"\bcin\s*>>",
        r"(?m)^\s*template\s*<", r"\bnullptr\b", r"\b(int|void)\s*main\s*\(",
        r"->\s*\w+", r"\b(const\s+)?auto\s+\w+\s*=", r"::\w+", r"\bendl\b",
        r"(?m)^\s*export\s+(module|class|struct)\b",
        r"(?m)^\s*(public|private|protected)\s*:\s*$",
        r"\b[A-Z]\w*\s*\*\s*\w+\s*[;=,)]",
        r"(?m)^\s*[A-Za-z_]\w*\*\s+\w+\s*;",
        r"(?m)^\s*(struct|union|enum)\s+\w+\s*$", r"\*\s*const\s+\w+",
        r"\btypeof\s*\(",
    ],
    "c": [
        r"#include\s*[<\"]", r"\bprintf\s*\(", r"\bscanf\s*\(",
        r"\b(malloc|calloc|realloc|free)\s*\(", r"\bFILE\s*\*",
        r"(?m)^\s*(struct|union|enum)\s+\w+\s*$", r"\*\s*const\s+\w+",
    ],
    "typescript": [
        r"(?m)^\s*interface\s+\w+", r":\s*(string|number|boolean|void|any|unknown|never)\b",
        r"\bimplements\s+\w+", r"(?m)^\s*type\s+\w+\s*=",
        r"\)\s*:\s*\w+\s*\{", r"!\s*[).]", r"\bas\s+(const|unknown|string|number)\b",
        r"(?m)^\s*import\s+type\b", r"\b\w+\?:\s*[A-Za-z_]", r"<[A-Z]\w*>\s*\(",
        r"@(Component|Injectable|NgModule|Directive|Pipe)\b",
        r":\s*[A-Z]\w*<[A-Za-z]", r"\bsignal<[A-Za-z]",
        r"(?m)^\s*(readonly|public|private|protected)\s+\w+",
        r"\bObservable<",
    ],
    "javascript": [
        r"\bfunction\s*\w*\s*\(", r"=>", r"\b(const|let|var)\s+\w+(\s*=|,|;)",
        r"\brequire\s*\(\s*['\"]", r"\bconsole\.\w+\s*\(", r"===", r"!==",
        r"(?m)^\s*export\s+(default|function|const|class)\b",
        r"\bmodule\.exports\b", r"\b(addEventListener|querySelector)\s*\(",
        r"(?m)^\s*import\s+[\w{},\s]+\s+from\s+['\"]", r"\$\{[^}]+\}",
    ],
    "sql": [
        r"(?im)^\s*(SELECT|WITH)\b[\s\S]{0,300}?\bFROM\b", r"(?im)\bINSERT\s+INTO\b",
        r"(?im)\bCREATE\s+TABLE\b", r"(?im)\bUPDATE\s+\w+\s+SET\b",
        r"(?im)\bDECLARE\s+@\w+", r"(?im)\bGROUP\s+BY\b", r"(?im)\bORDER\s+BY\b",
    ],
    "shell": [
        r"#!\s*/bin/(ba)?sh", r"(?m)^\s*(sudo|apt-get|chmod|export|curl|wget)\b",
        r"\bdone\b", r"(?m)\bfi\b\s*$", r"(?m)^\s*do\s*$", r"<<<",
        r"\[\[\s", r"\bxargs\b", r"\bredis-cli\b", r"\$\([^)]*\b(do|cat|date|ls)\b",
        r"(?m)^\s*(if|while|for)\b[^\n]*;\s*(then|do)\b",
        r"(?m)^\s*coproc\b", r"\bSC\d{3,4}\b", r"\$\{[A-Z_][A-Z0-9_]+\}",
        r"(?m)^\s*where\s+(node|npm|npx)\b",
        r"(?m)^\s*[A-Za-z][\w.-]*\s*=\s*\$\{[A-Z_]",
        r"<\s*<\(", r"\breadarray\b",
        r"(?m)^\$\s+(head|cat|ls|grep|awk|sed|find|echo)\b",
        r"(?m)^==>\s",
    ],
    "powershell": [
        r"\bGet-[A-Z]\w+", r"\bWrite-Output\b", r"\$null\b", r"-ErrorAction\b",
        r"(?m)^\s*param\s*\(", r"\bWrite-Host\b", r"\bCmdletBinding\b",
        r'`"', r"(?m)^\s*\.[A-Za-z_][\w.-]*\b",
    ],
    "swift": [
        r"\bimport\s+SwiftUI\b", r"(?m)^\s*(struct|class|enum|actor)\s+\w+\s*:\s*\w+",
        r"(?m)^\s*(public |private |fileprivate )?func\s+\w+",
        r"\bguard\s+let\b", r"@(State|Published|MainActor|globalActor|StateObject)\b",
        r"\btry\s+await\b", r"\bNotificationCenter\b",
        r"\{\s*[A-Za-z_]\w*\s+in\b", r"(?m)\w+:\s*\$\d+", r"\$\d+\b",
    ],
    "kotlin": [
        r"(?m)^\s*(private |public |internal |suspend )?(fun|val|var)\s+\w+\s*:\s*\w",
        r"\bcompanion\s+object\b", r"\bCoroutineScope\b",
        r"(?m)^\s*suspend\s+fun\b",
        r"(?m)^\s*@(Composable|JvmStatic|JvmOverloads)\b", r"\breified\b",
        r"(?m)^\s*(inline\s+)?fun\s+\w+\s*\([^)]*\b(String|Int|Context|Bitmap|"
        r"ImageView|View|Any|Long|Boolean|ViewModel)\b",
        r"\bviewModel\s*\{",
        r"(?m)^\s*val\s+\w+\s*=\s*\w",
        r"\bDispatchers\.(IO|Main|Default|Unconfined)\b",
        r"\.launch\s*\{", r"\bUuid\.random\(\)",
        r"(?m)^\s*fun\s+\w+\s*\([^)]*\)\s*:\s*\w+",
        r"@(Bean|ConditionalOnProperty|Service|Repository|Configuration|SpringBootApplication)\b",
        r"(?m)^\s*it\.\w+\s*=",
        r"(?m)^\s*fun\s*<", r"\bKClass<", r"\.filterIsInstance\(",
    ],
    "rust": [
        r"(?m)^\s*fn\s+\w+", r"\bvec!", r"\.into_iter\(\)",
        r"(?m)^\s*let\s+mut\s+\w+", r"::\s*\w+", r"\.to_string\(\)",
    ],
    "razor": [
        r"(?m)^\s*@page\s+[\"']", r"@code\s*\{", r"@\(\(MarkupString\)",
        r"<PageTitle>",
    ],
    "excel": [
        r"(?m)^\s*=[A-Z]+\(", r"\bLAMBDA\(", r"\bTEXTJOIN\(",
        r"\bXLOOKUP\b", r"\bVLOOKUP\b",
        r"(?m)FILTER\s*\(\s*[A-Z]+\d+", r"\bTODAY\(\)",
    ],
    "apache": [
        r"\bRewriteCond\b", r"\bRewriteRule\b", r"%\{REQUEST_FILENAME\}",
        r"(?m)^\s*(VirtualHost|ServerName|DocumentRoot|LoadModule)\b",
    ],
    "dart": [
        r"\bextends\s+(Bloc|Cubit|StatelessWidget|StatefulWidget|ChangeNotifier|"
        r"Equatable|State)\b",
        r"\bon<[A-Z]\w*>\s*\(", r"\bsetState\s*\(\s*\)\s*\{",
        r"\bBuildContext\b", r"\bWidget\s+build\s*\(",
        r"(?m)^\s*(Future|Stream|Widget)\b[^;{]*\s+\w+\s*\(",
        r"(?m)^\s*if\s*\(\s*\w+\s+is\s+[A-Z]\w+",
        r"(?m)^\s*(final|var)\s+\w+\s*=\s*[A-Z]\w+<",
        r"(?m)^\s*late\s+\w+", r"\bDuration\s*\(", r"\bconst\s+\w+\(",
    ],
    "fsharp": [
        r"(?m)^\s*inherit\s+\w+", r"(?m)^\s*override\s+\w",
        r"(?m)^\s*(member|static member)\s+\w",
        r"\bAssemblyLoadContext\b",
    ],
    "haskell": [
        r"\{-#\s*LANGUAGE", r"(?m)^\s*data\s+\w+(\s+\w+)*\s*=",
        r"\bforall\s+\w+\.", r"::\s*!", r"(?m)^\s*deriving\b",
        r"(?m)^\s*(instance|newtype)\s",
    ],
    "dataweave": [
        r"(?m)^%\s*dw\b", r"\bkeysOf\s*\(", r"(?m)^\s*output\s+application/",
        r"\bpayload\b.*\bmap\s*\(",
    ],
    "awk": [r'"[^"\n]*"\s*\(\s*[A-Za-z_]\w*\s*\)\s*"', r"(?m)\\\s*$"],
    "diff": [r"(?m)^diff --git\b", r"(?m)^@@ -\d+,\d+ \+\d+,\d+ @@",
             r"(?m)^index [0-9a-f]+\.\.[0-9a-f]+"],
    "prolog": [r":-", r"(?m)^\s*%[A-Z][A-Z ]+$"],
    "terraform": [
        r'(?m)^\s*resource\s+"[\w./-]+"',
        r"(?m)^\s*(terraform|provider|variable|output|locals)\s*[\[{=]",
        r"(?m)^\s*function\s*\(\s*\w+\s+\w+", r"\bvar\.[a-z_]\w*",
    ],
    "bicep": [
        r"(?m)^\s*resource\s+\w+\s+'[A-Za-z]",
        r"(?m)^\s*param\s+\w+\s+\w+", r"(?m)^\s*output\s+\w+\s+\w+",
    ],
    "puppet": [
        r"(?m)^\s*(file|package|service|notify|class)\s*\{",
        r"=>\s*'", r"(?m)^\s*content\s*=>",
    ],
    "lua": [
        r"(?m)^\s*local\s+\w+", r"""(?m)^\s*require\s*[\["']""",
        r"(?m)function\s+[\w.]+\s*\([^)]*\)\s*$",
        r"(?m)^\s*function\s*\([^)]*\)\s*$",
        r"\bvim\.(lsp|api|keymap|opt|g)\b", r"(?m)^\s*--(?!\[)",
        # 弱信号（匿名函数表构造）：单独出现不否决，需 >=2（见 detect_lang）
        r"(?m)=\s*function\s*\([^)]*\)\s*$", r"(?m)^\s*return\s*\{?\s*$",
        r"\bvim\.(fn|cmd|env|loop|notify|diagnostic|ui)\b", r"\blspconfig\.\w+",
        r"(?m)^\s*end,?\s*$",
    ],
    "qml": [r"\bComponent\.onCompleted\b",
            r"\bQt\.(binding|createQmlObject|createComponent)\b",
            r"(?m)^\s*(Loader|Component|Item|Rectangle|Timer|Column|Row)\s*\{",
            r"(?m)^\s*id\s*:\s*\w", r"\bsourceComponent\s*:"],
    "mquery": [
        r"Excel\.CurrentWorkbook", r'#"[^"]+"\s*=',
        r"\bTable\.(TransformColumnTypes|FillDown|Pivot|AddColumn|SelectRows|ReplaceValue)\b",
        r"(?m)^\s*let\s*$", r"\bInt64\.Type\b",
        r"(?m)^\s*=\s*Table\.", r"\bText\.Trim\b", r"\bas\s+text\s*=>",
    ],
    "dockerfile": [r"(?m)^\s*FROM\s+[\w.]+", r"(?m)^\s*(ARG|RUN|CMD|ENTRYPOINT|WORKDIR|COPY)\s"],
    "yaml": [r"(?m)^\s*\$schema\s*:", r"(?m)^\s*(allOf|oneOf|anyOf)\s*:",
             r"(?m)^\s*-\s+properties\s*:",
             r"(?m)^\s*[a-z][\w-]*\.[\w.-]*:\s*$",
             r"(?m)^\s*[a-z][\w-]*(?:-[\w.-]+)+:\s*$",
             r"\bjdbc:[a-z]+://", r"(?m)^\s*driver-class-name:",
             r"(?im)^\s*(parameters|steps|jobs|stages|schedules|resources|"
             r"variables|trigger|pr|strategy|services)\s*:\s*$",
             r"(?m)^\s*-\s*name\s*:", r"(?im)^\s*havingValue\s*:"],
    "vue": [r"<script\s+setup", r"\{#if\b", r"\{@render\b", r"\{/if\}",
            r"\b(v-if|v-for|@click|:bind)\s*=", r"(?m)^\s*on:\w+=",
            r"\{#(snippet|each|await)\b", r"\{/(snippet|each|await)\}", r"\{@const\b"],
    "st_pascal": [r"\w+\s*:=\s*[^=]", r"(?m)^\s*(FUNCTION|FUNCTION_BLOCK|PROGRAM)\b",
                  r"\bT[A-Z]\w+\.[A-Za-z]", r"'{3}"],
    "css": [r"(?m)^\s*@(media|keyframes|import)\b",
            r"(?m)^\s*(body|html|\*|#\w+|\.[\w-]+)\s*\{",
            r"(?m)^\s*[a-z-]+\s*:\s*[^;{}\n]+;\s*$"],
}
HARD_RE = {lg: [re.compile(p) for p in pats] for lg, pats in HARD.items()}
HTML_TAG_RE = re.compile(
    r"(?m)^\s*<(?:!DOCTYPE|/?(?:html|head|body|div|span|table|thead|tbody|tr|td|th|form|"
    r"input|button|script|style|link|meta|p|ul|ol|li|h[1-6]|label|select|option|a|img|br|nav|section))\b",
    re.I)
XML_TAG_RE = re.compile(r"(?m)^\s*<[A-Za-z_][\w.:-]*(?:\s+[\w:-]+=|/??>)")
JSX_TAG_RE = re.compile(r"<[A-Za-z][\w.]*(?:\s+[\w=:.'\"{}()-]*|\s*)?/>"
                        r"|</?[A-Za-z][\w.]*>|<[A-Z][\w.]*[\s>]")

# 会被 checker 实际执行的语言（其余仅识别，不判）
CHECKABLE = {"python", "javascript", "jsx", "typescript", "tsx", "cpp", "c"}
# 识别优先级：先命中硬标记且不被后续强组否决的语言胜出
PRIORITY = ["php", "python", "java", "csharp", "cpp", "c", "swift", "kotlin", "dart",
            "fsharp", "haskell", "rust", "r", "sql", "prolog", "shell", "powershell",
            "dockerfile", "terraform", "bicep", "dataweave", "diff", "awk",
            "puppet", "lua", "qml", "mquery", "razor", "excel", "apache",
            "st_pascal", "yaml", "vue", "typescript", "javascript", "css"]
# shell/powershell 需多个弱信号或一个强信号才算硬命中（避免 done/$null 等常见词误伤）
SHELL_STRONG = (r"<<<", r"\[\[\s", r"\bxargs\b", r"\bredis-cli\b", r"(?m)^\s*do\s*$",
                r"(?m)^\s*fi\s*$", r";\s*then\b", r";\s*do\b", r"#!\s*/bin/",
                r"(?m)^\s*coproc\b", r"\bSC\d{3,4}\b",
                r"(?m)^\s*[A-Za-z][\w.-]*\s*=\s*\$\{[A-Z_]",
                r"(?m)^\s*where\s+(node|npm|npx)\b",
                r"<\s*<\(", r"\breadarray\b",
                r"(?m)^\$\s+(head|cat|ls|grep|awk|sed|find|echo)\b", r"(?m)^==>\s",
                r"(?m)^\s*export\s+[A-Za-z_]\w*=")
PS_STRONG = (r"\bGet-[A-Z]\w+", r"\bWrite-Output\b", r"-ErrorAction\b", r"\bCmdletBinding\b",
             r'`"', r"(?m)^\s*\.[A-Za-z_][\w.-]*\b")
VETO_JS = ("php", "python", "java", "csharp", "swift", "kotlin", "dart", "fsharp",
           "haskell", "rust", "cpp", "c", "r", "sql", "prolog", "shell", "powershell",
           "dockerfile", "terraform", "bicep", "dataweave", "diff", "awk",
           "puppet", "lua", "qml", "mquery", "razor", "excel", "apache",
           "st_pascal", "yaml", "vue", "css")
# java/lua 弱信号门控：只有新追加的弱标记时需 >=2 个
JAVA_STRONG = (r"\bpublic\s+(class|interface|enum)\b", r"System\.out\.print",
               r"void\s+main\s*\(\s*String", r"(?m)^\s*import\s+java\.",
               r"\bnew\s+ArrayList\s*[<(]", r"\bprivate\s+(final\s+)?\w+\s+\w+\s*;",
               r"(?m)^\s*(?:final|abstract)\s+class\s+\w+",
               r"\bclass\s+\w+[^\n]*\bimplements\b")
LUA_STRONG = (r"(?m)^\s*local\s+\w+", r"""(?m)^\s*require\s*[\["']""",
              r"(?m)function\s+[\w.]+\s*\([^)]*\)\s*$",
              r"(?m)^\s*function\s*\([^)]*\)\s*$",
              r"\bvim\.(lsp|api|keymap|opt|g|fn|cmd|env|loop|notify|diagnostic|ui)\b",
              r"(?m)^\s*--(?!\[)", r"\blspconfig\.\w+")
# tag -> 弱语言先验（只在强信号缺失时不触发检查，仅统计用）
TAG_HINT = {
    "python": "python", "pandas": "python", "dataframe": "python", "numpy": "python",
    "javascript": "javascript", "reactjs": "jsx", "angular": "typescript",
    "typescript": "typescript", "node.js": "javascript",
    "c++": "cpp", "c": "c", "java": "java", "c#": "csharp",
    ".net": "csharp", "r": "r", "sql": "sql", "postgresql": "sql",
    "sql-server": "sql", "mysql": "sql", "html": "html", "css": "css",
    "php": "php", "flutter": "dart", "kotlin": "kotlin", "swift": "swift",
    "swiftui": "swift", "vba": "vba", "excel": "vba", "google-sheets": "sql",
}


ELLIPSIS_RE = re.compile(r"(?m)^\s*(?:\.\.\.|…|(?:#|//)\s*(?:\.\.\.|…))\s*$")


def _hard_scores(code):
    return {lg: sum(1 for rgx in regs if rgx.search(code))
            for lg, regs in HARD_RE.items()}


JS_FAMILY = {"javascript", "jsx", "typescript", "tsx"}
# python 围栏纠错：>=2 个同时出现才判 R（%>% 单独即可，在上方处理）
R_OVER_PY = (r"[^=!<>]<-%?\s", r"\bletters\[", r"\blibrary\s*\(",
             r"\bdata\.frame\s*\(", r"\btibble\s*\(", r"\bmutate\s*\(",
             r"\bglimpse\s*\(", r"\bfacet_\w+", r"\baes\s*\(",
             r"(?m)^\s*[a-z]\.\d+\s*=")


def detect_lang(info, code, tags):
    """硬标记优先级仲裁。返回 (lang, confident)。
    非 JS 语言命中即否决 js；显式围栏若与强硬标记冲突（作者误标）也纠正。"""
    explicit = INFO_MAP.get(info)
    # R 专属强信号（magrittr 管 %>%, 或 >=2 个 R 标志）：压过 python 围栏/分数
    r_strong = bool(re.search(r"%[><]?%", code)) or \
        sum(1 for p in R_OVER_PY if re.search(p, code)) >= 2
    if r_strong and explicit in (None, "python"):
        return "r", False
    # 非 JS 家族的显式围栏直接信任（py/cpp/r/...）
    if explicit is not None and explicit not in JS_FAMILY:
        return explicit, explicit in CHECKABLE
    scores = _hard_scores(code)
    if r_strong:
        scores["python"] = 0
    # JS/TS 信号在剥掉 python/R 风格 # 注释的文本上重算（注释里的 => 不算）
    code_no_hash = re.sub(r"(?m)#.*$", "", code)
    for lg in ("javascript", "typescript"):
        scores[lg] = sum(1 for rgx in HARD_RE[lg] if rgx.search(code_no_hash))
    n_html = len(HTML_TAG_RE.findall(code))
    n_xml = len(XML_TAG_RE.findall(code))
    n_jsx = len(JSX_TAG_RE.findall(code))
    # XML 声明头（log4j2 / pom / AndroidManifest 等配置）
    if re.match(r"\s*<\?xml\s", code):
        return "xml", False

    # shell/powershell：弱词(done/$null)需配合强信号，避免 JS 变量误伤
    if scores["shell"] > 0 and not any(re.search(p, code) for p in SHELL_STRONG):
        scores["shell"] = 0
    if scores["powershell"] > 0 and not any(re.search(p, code) for p in PS_STRONG):
        scores["powershell"] = 0
    if scores["java"] > 0 and not any(re.search(p, code) for p in JAVA_STRONG):
        if scores["java"] < 2:
            scores["java"] = 0
    if scores["lua"] > 0 and not any(re.search(p, code) for p in LUA_STRONG):
        if scores["lua"] < 2:
            scores["lua"] = 0
    # C vs C++：共享 #include；出现 C++ 专属标记归 cpp，否则 C stdio 才算 c
    if scores["cpp"] > 0:
        scores["c"] = 0
    # C# 与 Java 共享 public class；using System/namespace/Console 是 C# 专属
    if scores["csharp"] > 0:
        scores["java"] = 0
    # 否决：非 JS 语言块里的 => / const / function / ${} 不是 js
    if sum(scores.get(k, 0) for k in VETO_JS) > 0:
        scores["javascript"] = 0
        scores["typescript"] = 0
    # 标记页面：多 HTML 标签 + 原生 class= 属性(jQuery/ASP.NET 混合页) -> html；
    # React JSX 用 className，不受此规则影响
    sys_strong = sum(scores.get(k, 0) for k in VETO_JS)
    has_html_class = bool(re.search(r"(?m)<\w+[^>]*\bclass\s*=", code)) and \
        "className" not in code
    if n_html >= 3 and sys_strong == 0 and has_html_class:
        return "html", False
    # <script>...</script> 混排的 HTML 文档节选
    if n_html >= 2 and re.search(r"</?script[\s>]", code) and \
            sys_strong == 0 and scores["vue"] == 0:
        return "html", False
    # Angular 模板：[prop]="..." 属性绑定 / @let @if @for 控制流块
    n_custom_tag = len(re.findall(r"(?m)</?[a-z][\w]*-[\w-]+[\s>/]", code))
    ang_bind = bool(re.search(r"(?m)<[\w-]+[^>]*\s\[[\w.]+]\s*=", code))
    ang_flow = bool(re.search(r"@(let|if|for|switch)\b", code)) and \
        (n_html + n_custom_tag > 0)
    if (ang_bind or ang_flow) and sys_strong == 0:
        return "html", False
    script_strong = sys_strong + scores["javascript"] + scores["typescript"]
    if (n_html or n_xml) and script_strong == 0:
        return ("html" if n_html else "xml"), False

    # 显式 JS 家族围栏：仅当出现 >=2 个强非 JS 硬标记时才纠正（作者围栏误标）
    if explicit in JS_FAMILY and sys_strong < 2:
        return explicit, True

    for lg in PRIORITY:
        if scores.get(lg, 0) > 0:
            if lg == "javascript" and n_jsx > 0:
                return "jsx", True
            if lg == "typescript" and n_jsx > 0:
                return "tsx", True
            return lg, lg in CHECKABLE

    # 无硬信号：tag 先验（不 confident，不检查）
    for t in tags:
        if t in TAG_HINT:
            return TAG_HINT[t], False
    return "unknown", False


# ---------------------------------------------------------------- Python 检查

SAFE_ROOTS = {
    "numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn", "torch",
    "tensorflow", "requests", "json", "os", "re", "sys", "math", "itertools",
    "collections", "datetime", "functools", "typing", "pathlib", "subprocess",
    "asyncio", "csv", "pickle", "shutil", "time", "random", "logging",
    "sqlite3", "argparse", "io", "base64", "hashlib", "textwrap", "copy",
    "abc", "enum", "dataclasses", "operator", "string", "struct", "tempfile",
    "threading", "multiprocessing", "queue", "warnings", "xml", "html",
    "urllib", "http", "socket", "signal", "gc", "inspect", "importlib",
    "statsmodels", "polars", "pyarrow", "tqdm", "yaml", "bs4", "PIL",
}
PYFLAKES_WHITELIST = {
    "DuplicateArgument", "ReturnOutsideFunction", "YieldOutsideFunction",
    "ContinueOutsideLoop", "BreakOutsideLoop", "DefaultExceptNotLast",
    "StarredAssignmentError", "FStringError", "IfTuple", "Assertion_syntax",
}

_MISSING = object()            # 与合法属性值 None 区分(numpy.newaxis IS None)
_import_cache = {}             # root -> module | None
_import_lock = __import__("threading").Lock()


def _load_module(root):
    if root in _import_cache:
        return _import_cache[root]
    if root not in SAFE_ROOTS:
        _import_cache[root] = None
        return None
    with _import_lock:
        if root in _import_cache:
            return _import_cache[root]
        try:
            m = importlib.import_module(root)
        except Exception:
            m = None
        _import_cache[root] = m
        return m


def _ev_line(code, lineno):
    lines = code.splitlines()
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:120]
    return ""


TRUNC_MSGS = ("expected an indented block", "unexpected indent",
              "unexpected eof", "unindent does not match", "outside function",
              "outside loop", "outside class", "too many nested",
              "expected an expression")
MID_START = ("elif ", "else:", "else :", "except", "finally:")


def python_fragment(code, err_msg=""):
    """判断失败块是否为从完整程序中截取的片段（节选不视为候选缺陷）。"""
    lines = [ln for ln in code.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return True
    first = lines[0]
    if first[:1].isspace():
        return True
    if first.lstrip().startswith(MID_START):
        return True
    if ELLIPSIS_RE.search(code):
        return True
    m = (err_msg or "").lower()
    return any(t in m for t in TRUNC_MSGS)


def check_python(code):
    """-> (findings, stats, fragment) 仅高精度信号。"""
    findings = []
    stats = {"api_verified": 0, "api_bad": 0, "api_modules": 0}
    tree = None
    try:
        tree = pyast.parse(code)
    except SyntaxError as e:
        if python_fragment(code, e.msg):
            return findings, stats, True
        findings.append({
            "tool": "python-ast", "line": e.lineno or 1,
            "message": f"SyntaxError: {e.msg}",
            "evidence": _ev_line(code, e.lineno or 1),
        })
        return findings, stats, False  # 语法已错，后续分析无意义

    # pyflakes 高精度子集（片段上 UndefinedName 误报太多，不收）
    try:
        from pyflakes import checker as pfc
        chk = pfc.Checker(tree, filename="<snippet>")
        for msg in chk.messages:
            if type(msg).__name__ in PYFLAKES_WHITELIST:
                findings.append({
                    "tool": "pyflakes", "line": msg.lineno,
                    "message": str(msg).split(" ", 1)[-1][:160],
                    "evidence": _ev_line(code, msg.lineno),
                })
    except Exception:
        pass

    # API 存在性：别名表仅来自块内 import；模块在白名单内才导入
    aliases = {}   # 本地名 -> 模块路径
    for node in pyast.walk(tree):
        if isinstance(node, pyast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in SAFE_ROOTS:
                    aliases[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, pyast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in SAFE_ROOTS:
                mod = _load_module(root)
                if mod is not None:
                    stats["api_modules"] += 1
                    for a in node.names:
                        if a.name == "*":
                            continue
                        full = node.module + "." + a.name
                        sub = _subattr(mod, node.module, a.name)
                        if sub is _MISSING:
                            stats["api_bad"] += 1
                            findings.append({
                                "tool": "api-index", "line": node.lineno,
                                "message": f"import fails: {full} does not exist "
                                           f"in installed {root}",
                                "evidence": _ev_line(code, node.lineno),
                            })
                        else:
                            stats["api_verified"] += 1
                            if a.asname:
                                aliases[a.asname] = full
                            else:
                                aliases[a.name] = full

    # 属性链：root 必须是 import 进来的模块名；遇到 Call 即停（实例属性无法静态判）
    def chain_root(node):
        """沿 Attribute/Call 下溯到 Name；Call 之上不可信。返回 (root_name, attrs, ok)。"""
        attrs = []
        cur = node
        while isinstance(cur, pyast.Attribute):
            attrs.append(cur.attr)
            cur = cur.value
        if isinstance(cur, pyast.Call):
            return None, None, False
        if isinstance(cur, pyast.Name):
            return cur.id, list(reversed(attrs)), True
        return None, None, False

    seen = set()
    for node in pyast.walk(tree):
        if not isinstance(node, pyast.Attribute):
            continue
        root_name, attrs, ok = chain_root(node)
        if not ok or root_name not in aliases or not attrs:
            continue
        root_path = aliases[root_name]
        root_mod_name = root_path.split(".")[0]
        mod = _load_module(root_mod_name)
        if mod is None:
            continue
        # 逐级解析：submodule 可继续；普通对象验证一级即停
        cur_obj = mod
        cur_path = root_mod_name
        resolved = root_path.split(".")[1:]
        bad = False
        for seg in resolved + attrs:
            sub = _subattr(cur_obj, cur_path, seg)
            if sub is _MISSING:
                bad = True
                cur_path += "." + seg
                break
            cur_obj, cur_path = sub, cur_path + "." + seg
            if not isinstance(cur_obj, type(sys)):
                break  # 到达普通对象：链上更深属性属于实例，停止
        key = (root_name, tuple(attrs), node.lineno)
        if bad and key not in seen:
            seen.add(key)
            stats["api_bad"] += 1
            findings.append({
                "tool": "api-index", "line": node.lineno,
                "message": f"attribute not found: {cur_path} "
                           f"(installed {root_mod_name} has no such member)",
                "evidence": _ev_line(code, node.lineno),
            })
        elif not bad:
            stats["api_verified"] += 1
    return findings, stats, False


def _subattr(mod, mod_path, attr):
    """模块上取成员；子模块先 import；不存在返回 _MISSING（不能用 None：
    numpy.newaxis 等合法成员的值就是 None）。"""
    try:
        return importlib.import_module(mod_path + "." + attr)
    except Exception:
        pass
    return getattr(mod, attr, _MISSING)


# ---------------------------------------------------------------- JavaScript 检查

import threading as _threading
_ts_tls = _threading.local()


def _ts_parser(lang):
    """每线程独立 Parser；lang in javascript/typescript/tsx（jsx 用 js 语法）。"""
    from tree_sitter import Language, Parser
    import tree_sitter_javascript as tsjs
    import tree_sitter_typescript as tsts
    cache = getattr(_ts_tls, "langs", None)
    if cache is None:
        cache = _ts_tls.langs = {
            "javascript": Language(tsjs.language()),
            "typescript": Language(tsts.language_typescript()),
            "tsx": Language(tsts.language_tsx()),
        }
    key = "javascript" if lang == "jsx" else lang
    return Parser(cache[key])


METHOD_EXCERPT_RE = re.compile(
    r"^\s*[A-Za-z_$][\w$]*\s*\([^;{}]*\)\s*(?::\s*[\w.<>\[\]| ]+)?\s*\{?\s*$")
TYPED_PROP_RE = re.compile(
    r"^\s*(?:readonly |public |private |protected )?"
    r"[A-Za-z_$][\w$]*[?!]?\s*:\s*\S")
# 脱离类体的修饰符字段声明（readonly x = ... / static y = ...）
MEMBER_FIELD_RE = re.compile(
    r"^\s*(?:readonly|public|private|protected|static)\s+"
    r"[A-Za-z_$][\w$]*[?!]?\s*=")
JSON_LINE_RE = re.compile(
    r'^\s*(?:"[^"\n]*"\s*:|[{\[\]},]+(?:\s*$|//)|"[^"\n]*",?\s*$|-\s+\S)')
CLOSER_RE = re.compile(r"^[\s})\];,]+$")
# 包装声明：类成员节选的方法体内允许 let/return/=>/import，只排除这些
JS_WRAPPER_RE = re.compile(r"\bfunction\b|\bclass\b|\bexport\b")
PLACEHOLDER_RE = re.compile(
    r'''<insert\b|<INSERT\b|<your[ _-]|<replace[ _-]|<TODO|"\.\.\."\s*:''', re.I)
BENCH_LINE_RE = re.compile(
    r".+\S\s*=>\s*[\d.]+\s*[a-z]"
)  # '=> 8.5ms'、'=> 4 sum e 4 multiplication' 等基准/注释文本行
COORD_LINE_RE = re.compile(r"^\s*\w+\s*=>\s*\(\s*\w+\s*:\s*[^()]+\)\s*$")
SMART_QUOTE_RE = re.compile(r"[\u201c\u201d\u2018\u2019]")
INLINE_ELLIPSIS_RE = re.compile(r"[,(\[]\s*\.\.\.\s*[,)\]]")
TRUNC_TAG_RE = re.compile(r"</[A-Za-z]{0,15}$")
REGEX_EXPLAIN_RE = re.compile(
    r"^\s*(?:\(\?:|\[\^?|\\|\|[^A-Za-z0-9]?\s*$)[^#\n]*#\s+[A-Za-z]")
SLASH_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _bracket_depth(code):
    """粗略括号净额（忽略字符串/模板/注释）；>0 表示末尾有未闭合块。"""
    depth = 0
    i, n = 0, len(code)
    quote = None
    while i < n:
        ch = code[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in "\"'`":
            quote = ch
        elif ch == "/" and i + 1 < n and code[i + 1] == "/":
            j = code.find("\n", i)
            i = n if j < 0 else j
            continue
        elif ch == "/" and i + 1 < n and code[i + 1] == "*":
            j = code.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        i += 1
    return depth


def _ts_error_rows(parser, code):
    tree = parser.parse(code.encode("utf-8"))
    if not tree.root_node.has_error:
        return None
    rows = {}
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "ERROR" or n.is_missing:
            ln = n.start_point[0] + 1
            rows.setdefault(ln, "missing token" if n.is_missing else "syntax error")
        stack.extend(n.children)
    return rows


def js_excerpt(code, rows):
    """解析失败但更可能是节选/伪代码/输出文本，不判候选缺陷。"""
    all_lines = code.splitlines()
    lines = [ln for ln in all_lines if ln.strip()]
    n = len(lines)
    if not lines:
        return ""
    total = len(all_lines)
    code_nc = SLASH_COMMENT_RE.sub("", code)
    has_wrapper = bool(JS_WRAPPER_RE.search(code_nc))
    # 括号净额 >0 且错误靠近文末，或多处错误（>=3 行）且整体未闭合：节选
    if rows and _bracket_depth(code) > 0 and (
            any(ln >= total - 1 for ln in rows) or len(rows) >= 3):
        return "truncated excerpt (unclosed block at EOF)"
    # 最后一个非空行是被截断的闭合标签（</di、</Drop 等）
    if TRUNC_TAG_RE.search(lines[-1].rstrip()):
        return "truncated excerpt (cut-off closing tag)"
    # 正则表达式的逐行讲解文本（含行尾注释的元字符行 >=2）
    if sum(bool(REGEX_EXPLAIN_RE.match(ln)) for ln in lines) >= 2:
        return "annotated regex walkthrough text"
    # 错误只在末尾闭合括号行：开头被截掉的片段
    if rows and n >= 2:
        if all(ln >= n - 1 for ln in rows) and \
                all(CLOSER_RE.match(lines[ln - 1]) for ln in rows if ln <= n):
            return "truncated excerpt (unmatched closers)"
    # 首行以 '.' 开头：方法链中段节选
    if not has_wrapper and lines[0].lstrip().startswith("."):
        return "method-chain continuation excerpt"
    # 类/对象成员节选：前 3 行出现裸方法签名/类型化属性/constructor，且无包装声明
    if not has_wrapper:
        head = lines[:3]
        if any(METHOD_EXCERPT_RE.match(ln) for ln in head) or \
                any(TYPED_PROP_RE.match(ln) for ln in head) or \
                any(MEMBER_FIELD_RE.match(ln) for ln in head) or \
                any(ln.lstrip().startswith("constructor(") for ln in head):
            return "class/object member excerpt"
    # JSON/配置片段（键行、括号行、字符串行占绝大多数，无 => / 语句分号）
    if n >= 3 and "=>" not in code:
        n_jsonish = sum(bool(JSON_LINE_RE.match(ln)) for ln in lines)
        if n_jsonish / n >= 0.8 and ";" not in code and \
                not re.search(r"\bfunction\b|\b(?:const|let|var)\s+\w+", code):
            return "JSON/config fragment excerpt"
    # benchmark/控制台输出文本（与 wrapper 无关：输出行里可能含 function 字样）
    n_bench = sum(bool(BENCH_LINE_RE.match(ln)) for ln in lines)
    if n_bench >= 2 or (n_bench >= 1 and n <= 2):
        return "console output / benchmark text"
    # 'r0 => (x: 10, y: 20)' 形式的坐标/枚举列表（>=2 行）
    if sum(bool(COORD_LINE_RE.match(ln)) for ln in lines) >= 2:
        return "coordinate/enum listing"
    # 极短块且无箭头/包装声明（多半是输出/配置/其他语言残片）
    if n <= 3 and not has_wrapper and "=>" not in code:
        return "short non-structural block"
    return ""


def check_javascript(code, lang="javascript"):
    """TSX/TS/JS 三语法依次解析（TSX 是最大超集）；全部失败才认定缺陷。
    -> (findings, (status, note))"""
    if ELLIPSIS_RE.search(code) or "…" in code:
        return [], ("snippet", "excerpt with omission placeholder")
    if PLACEHOLDER_RE.search(code):
        return [], ("snippet", "pseudo-code with <insert ...> placeholder")
    if SMART_QUOTE_RE.search(code):
        return [], ("snippet", "curly-quote mangled code (editor artifact)")
    if INLINE_ELLIPSIS_RE.search(code):
        return [], ("snippet", "inline omission placeholder (..., )")
    try:
        rows = None
        for grammar in ("tsx", "typescript", "javascript"):
            rows = _ts_error_rows(_ts_parser(grammar), code)
            if rows is None:
                return [], ("ok", "")
    except Exception as e:
        return [], ("unverified", f"tree-sitter unavailable: {type(e).__name__}")
    note = js_excerpt(code, rows)
    if note:
        return [], ("snippet", note)
    findings = [{"tool": "tree-sitter", "line": ln, "message": rows[ln],
                 "evidence": _ev_line(code, ln)} for ln in sorted(rows)[:3]]
    return findings, ("ok", "")


# ---------------------------------------------------------------- C / C++ 检查

GCC_ERR_RE = re.compile(r"^[^:]+\.c(pp)?:(\d+):\d+:\s*(?:fatal )?error:\s*(.*)$")


def check_gcc(code, std, compiler):
    """只对'完整块'跑 -fsyntax-only；片段 -> snippet_unverified。"""
    complete = ("#include" in code) and ("int main" in code or
                                         re.search(r"\b(FILE|printf|scanf)\b", code) and
                                         std == "c11")
    if not complete:
        return None  # 调用方记 snippet_unverified
    suffix = ".cpp" if compiler == "g++" else ".c"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            [compiler, f"-std={std}", "-fsyntax-only", "-w", "-fmax-errors=5", path],
            capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        return {"timeout": True, "findings": []}
    finally:
        os.unlink(path)
    if proc.returncode == 0:
        return {"timeout": False, "findings": []}
    findings = []
    for line in (proc.stderr or "").splitlines():
        m = GCC_ERR_RE.match(line.strip())
        if m:
            ln = int(m.group(2))  # group1 是可选的 pp
            findings.append({
                "tool": compiler, "line": ln,
                "message": m.group(3)[:160],
                "evidence": _ev_line(code, ln),
            })
        if len(findings) >= 5:
            break
    return {"timeout": False, "findings": findings}


# ---------------------------------------------------------------- 单块/单候选

def analyze_block(info, code, tags):
    lang, confident = detect_lang(info, code, tags)
    res = {"lang": lang, "confident_lang": confident, "n_lines": len(code.splitlines()),
           "status": "unverified", "findings": [], "api_verified": 0, "api_bad": 0,
           "note": ""}
    if not code.strip():
        res["status"] = "empty"
        return res
    if not confident or lang not in CHECKABLE:
        res["status"] = "unsupported" if lang not in CHECKABLE else "ambiguous"
        res["note"] = "language not confidently identified / no local oracle"
        return res
    if lang == "python":
        f, st, frag = check_python(code)
        res["findings"] = f
        res["api_verified"], res["api_bad"] = st["api_verified"], st["api_bad"]
        if frag:
            res["status"], res["note"] = "snippet", "incomplete excerpt / truncated block"
        else:
            res["status"] = "defects" if f else "checked_clean"
    elif lang in ("javascript", "jsx", "typescript", "tsx"):
        f, (status, note) = check_javascript(code, lang)
        res["findings"] = f
        if status == "snippet":
            res["status"], res["note"] = "snippet", note
        elif status == "unverified":
            res["status"], res["note"] = "unverified", note
        else:
            res["status"] = "defects" if f else "checked_clean"
    elif lang in ("cpp", "c"):
        std, compiler = ("c++20", "g++") if lang == "cpp" else ("c11", "gcc")
        r = check_gcc(code, std, compiler)
        if r is None:
            res["status"], res["note"] = "snippet", "incomplete fragment (no include/main)"
        elif r.get("timeout"):
            res["status"], res["note"] = "unverified", "compiler timeout"
        else:
            res["findings"] = r["findings"]
            res["status"] = "defects" if r["findings"] else "checked_clean"
    return res


def analyze_candidate(text, tags):
    blocks = extract_blocks(text)
    bres = [analyze_block(info, code, tags) for info, code in blocks]
    n_find = sum(len(b["findings"]) for b in bres)
    n_clean = sum(1 for b in bres if b["status"] == "checked_clean")
    n_snip = sum(1 for b in bres if b["status"] in
                 ("snippet", "ambiguous", "unsupported", "unverified"))
    if not blocks:
        verdict = "no_code"
    elif n_find:
        verdict = "static_defect"
    elif n_clean:
        verdict = "checked_clean"
    else:
        verdict = "unverifiable"
    return {"n_blocks": len(blocks), "verdict": verdict,
            "n_clean_blocks": n_clean, "n_unverifiable_blocks": n_snip,
            "blocks": [dict(b, code=None) for b in bres]}  # 不缓存代码原文，省空间


def analyze_payload(rec):
    user = rec["user"]
    tags = question_tags(user)
    cands = {}
    for letter, text in split_candidates(user):
        cands[letter] = analyze_candidate(text, tags)
    return {"QuestionId": int(rec["QuestionId"]), "candidates": cands}


# ---------------------------------------------------------------- 报告渲染

def render_report(analysis, max_findings_per_cand=4):
    """确定性证据文本，供 A2 prompt 注入 / A4 旁证。"""
    lines = ["[Deterministic tool verification — static analysis only; "
             "no semantic or runtime guarantee]"]
    for letter, c in sorted(analysis["candidates"].items()):
        if c["verdict"] == "no_code":
            lines.append(f"Candidate {letter}: no code block -> tools say nothing")
            continue
        head = (f"Candidate {letter}: verdict={c['verdict']}; "
                f"{c['n_blocks']} code block(s); "
                f"{c['n_clean_blocks']} statically clean, "
                f"{c['n_unverifiable_blocks']} unverifiable fragments")
        lines.append(head)
        shown = 0
        for bi, b in enumerate(c["blocks"], 1):
            for fnd in b["findings"][:max_findings_per_cand]:
                if shown >= max_findings_per_cand:
                    break
                lines.append(
                    f"  block#{bi} [{b['lang']}] {fnd['tool']} L{fnd['line']}: "
                    f"{fnd['message']}")
                if fnd.get("evidence"):
                    lines.append(f"      | {fnd['evidence']}")
                shown += 1
        if c["verdict"] == "checked_clean":
            lines.append("  -> no static defect detected by available tools "
                         "(does NOT imply semantic correctness)")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI 批跑

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payloads", default="/root/autodl-tmp/val_payloads.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/tool_cache_val.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    recs = []
    for i, line in enumerate(open(args.payloads, encoding="utf-8")):
        if args.limit and i >= args.limit:
            break
        recs.append(json.loads(line))
    print(f"[toolcheck] {len(recs)} payloads, workers={args.workers}", flush=True)

    results = [None] * len(recs)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(analyze_payload, r): i for i, r in enumerate(recs)}
        done = 0
        for fut, i in futs.items():
            results[i] = fut.result()
            done += 1
            if done % 200 == 0:
                print(f"[toolcheck] {done}/{len(recs)}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[toolcheck] wrote {args.out}")

    # ---- 覆盖率/信号统计 ----
    from collections import Counter
    q_with_checked = 0
    q_with_defect = 0
    cand_v = Counter()
    block_lang = Counter()
    block_status = Counter()
    find_tools = Counter()
    api_v = api_b = 0
    for r in results:
        checked = defect = False
        for c in r["candidates"].values():
            cand_v[c["verdict"]] += 1
            for b in c["blocks"]:
                block_lang[b["lang"]] += 1
                block_status[b["status"]] += 1
                if b["status"] == "checked_clean":
                    checked = True
                if b["status"] == "defects":
                    checked = defect = True
                    for fnd in b["findings"]:
                        find_tools[fnd["tool"]] += 1
                api_v += b["api_verified"]
                api_b += b["api_bad"]
        q_with_checked += checked
        q_with_defect += defect
    n = len(results)
    print(f"\n题级覆盖: 含>=1个被工具实际检查块 = {q_with_checked}/{n} ({q_with_checked/n:.3f})")
    print(f"          含>=1个静态缺陷块       = {q_with_defect}/{n} ({q_with_defect/n:.3f})")
    print("候选 verdict:", dict(cand_v))
    print("块语言:", dict(block_lang.most_common()))
    print("块状态:", dict(block_status.most_common()))
    print("缺陷来源:", dict(find_tools.most_common()))
    print(f"API: verified={api_v} bad={api_b}")


if __name__ == "__main__":
    main()
