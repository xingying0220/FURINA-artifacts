# -*- coding: utf-8 -*-
import tree_sitter_javascript as tsjs
import tree_sitter_typescript as tsts
from tree_sitter import Language, Parser

print("js exports:", [x for x in dir(tsjs) if not x.startswith("_")])
print("ts exports:", [x for x in dir(tsts) if not x.startswith("_")])

JS = Language(tsjs.language())
p = Parser(JS)
samples = {
    "modern_js": "const a = b ?? 1; const c = d?.x; const f = async () => await g();",
    "jsx": "const el = <div ref={r}>{name ?? 'x'}</div>;",
    "bad_js": "const a = = 1;",
}
for name, src in samples.items():
    tree = p.parse(src.encode())
    errs = []
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "ERROR" or n.is_missing:
            errs.append((n.type, n.start_point[0] + 1))
        stack.extend(n.children)
    print(name, "has_error=", tree.root_node.has_error, "errors=", errs[:4])

# TS / TSX
for cand in ("language_typescript", "language_tsx"):
    fn = getattr(tsts, cand, None)
    print(cand, "callable:", callable(fn))
    if fn:
        L = Language(fn())
        pp = Parser(L)
        src = "const x: string = 'a'; function f(a: number): void {}"
        if cand == "language_tsx":
            src = "const el = <div>{x}</div>; const y: number = 1;"
        t = pp.parse(src.encode())
        print("  parse has_error=", t.root_node.has_error)
