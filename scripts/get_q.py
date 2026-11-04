import json, re, html

def html_to_text(raw):
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>", lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>", lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()

# 从 teacher_payloads 拿用户输入
with open('/root/autodl-tmp/teacher_payloads.jsonl', encoding='utf-8') as f:
    for line in f:
        it = json.loads(line)
        if it['QuestionId'] == 79998978:
            print('=== USER INPUT ===')
            print(it['user'])
            break
