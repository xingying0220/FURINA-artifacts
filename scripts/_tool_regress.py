# -*- coding: utf-8 -*-
"""a2_toolcheck 规则回归：内联样例，期望 verdict 写在每行。"""
import importlib.util, os
_here = os.path.dirname(os.path.abspath(__file__))
_path = os.path.join(_here, "a2_toolcheck.py")
if not os.path.exists(_path):
    _path = "/root/autodl-tmp/scripts/a2_toolcheck.py"
spec = importlib.util.spec_from_file_location("tc", _path)
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

CASES = [
    # (名称, info, 代码, 期望: defect/clean/snippet/other)
    ("jsx_true_paren", "jsx", """<Toast
 handleCloseToast={() => setToast(prev => ({...prev,isShowed:false})}
 color={toast.color}
 message={toast. Message}
 ></Toast>""", "defect"),
    ("canvas_missing_dot", "js", """fabric.loadSVGFromString(svg).then((result) => {
  canvas.add(...(result.objects.filter((obj) => !!obj)))renderAll();
});""", "defect"),
    ("trailing_prose", "js", """function onEdit(e) {
  let same = [... new Set(seated)].length == seated.length; Checks for duplicates
  if(seated && !same){ e.range.setValue(""); }
}""", "defect"),
    ("valid_middleware", "ts", """import { cookies } from "next/headers"

export default clerkMiddleware(async (auth, req: NextRequest) => {
  const { sessionClaims } = await auth()
  const cookieStore = await cookies()
  const tempMyField = cookieStore.get('x')?.value
  return tempMyField;
});
""", "clean"),
    ("method_excerpt", "js", """getFirstApi(){
  let sub1$ = this.myService.firstApi().subscribe((data) => doingSomethingWithData)
  return sub1$
}""", "snippet"),
    ("member_prop_excerpt", "ts", """@Expose()
@Transform(({ obj }) => obj.user.userName)
createdBy!: string;""", "snippet"),
    ("php_wordpress", "php", """add_filter( 'woocommerce_short_description', 'f' );
function f( $description ){
  global $post;
  $description .= do_shortcode('[x]');
  return $description;
}""", "other"),
    ("terraform", "hcl", """resource "azurerm_managed_disk" "vm" {
  count = 2
  name = "vm-disk-${each.key}"
}""", "other"),
    ("kotlin", "kotlin", """@JvmStatic
fun addImage(url: String?, img: ImageView?, width: Int, height: Int) {
  Picasso.get().load(url)
}""", "other"),
    ("css_body", "css", """body {
  font-size: 100%;
  font-family: sans-serif;
}""", "other"),
    ("readarray_bash", "bash", """readarray -d '' -t files < <(find . -type f -print0)
printf '>>> |%s|\\n' "${files[@]}\"""", "other"),
    ("haskell", "haskell", """{-# LANGUAGE TypeApplications #-}
data First a = forall b. SomeClass a b => First a
x = First @_ @String True""", "other"),
    ("valid_js_clean", "js", """function add(a, b) {
  const c = a + b;
  return c;
}""", "clean"),
    ("unclosed_eof", "ts", """export async function POST(request: Request) {
  const x = await request.json();
  return new Response(x);""", "snippet"),
    ("log4j_xml", "xml", """<?xml version="1.0" encoding="UTF-8"?>
<Configuration status="WARN">
  <Properties>
    <Property name="P">%d{yyyy} %msg%n</Property>
  </Properties>
</Configuration>""", "other"),
    ("r_datatable", "r", """rbindlist(
  lapply(1:2, function(i){
    if(i == 1){
      DTmtcars[, .(
        QSEC = mean(qsec),
        DISP = sum(disp)/.N),
      by = gear]
    }
  }))""", "other"),
    ("lua_neovim", "lua", """["omnisharp"] = function()
  lspconfig.omnisharp.setup({
    capabilities = capabilities,
    cmd = { vim.fn.stdpath("data") .. "/mason/packages/omnisharp/run" },
  })
end,""", "other"),
    ("java_final_class", "java", """final class LinkedValues extends AbstractCollection<V>
    implements SequencedCollection<V> {
  public V getFirst() { return null; }
}""", "other"),
    ("csharp_expr_prop", "csharp", """[ObservableProperty]
public decimal _count;
public int DecimalPlaces => DecimalPlacesHelper.GetDecimalPlaces(this);
partial void OnCountChanged(decimal value) { }""", "other"),
    ("kotlin_generic_fun", "kotlin", """fun <T : TripManagerModule> getModule(moduleType: KClass<T>): T? =
  modules
    .filterIsInstance(moduleType.java)
    .firstOrNull()""", "other"),
    ("powershell_escape", "ps1", """$volume = " -v `"//c/host/path:/container/path`" "
.\\print_argv.exe run --rm -it ${volume} my_image
# [0] run""", "other"),
    ("angular_template", "jsx", """<h1>Parent Component</h1>

@let input1 = (dataStream$ | async)?.result1;
<child
  [ngStyle]="{ 'visibility': loading() ? 'hidden' : 'unset' }"
  [input1]="input1">
</child>""", "other"),
    ("json_fragment", "js", """"command": "/ucrt64/bin/gcc",
"args": [
  "-fdiagnostics-color=always",
  "-g"
],""", "snippet"),
    ("readonly_member_field", "ts", """readonly isLoadingRouteConfig$ = this.router.events.pipe(
  filter(ev => ev instanceof X),
  switchMap(ev => (cond ? timer(250).pipe(map(() => true)) : of(false))));""", "snippet"),
    ("smart_quote_imports", "js", """import “dotenv/config”;
import path from “node:path”;

export default defineConfig({});""", "snippet"),
    ("r_mislabeled_py_fence", "python", """cd.2012 <- letters[1:10]
df_test <- data.frame(a = 1:3) %>%
  mutate(b = a + 1)
glimpse(df_test)""", "other"),
]

ok = True
for name, info, code, expect in CASES:
    f = []
    lang, confident = tc.detect_lang(info, code, [])
    if lang in ("python",):
        f, st = tc.check_python(code)[:2]
    elif lang in ("javascript", "jsx", "typescript", "tsx"):
        f, st = tc.check_javascript(code, lang)
    elif lang in ("cpp", "c"):
        f, st = tc.check_gcc(code, lang)
    else:
        st = ("unsupported", lang)
    status = st[0]
    if expect == "defect":
        good = bool(f)
    elif expect == "clean":
        good = status == "ok" and not f
    elif expect == "snippet":
        good = status == "snippet"
    else:
        good = not confident or status in ("unsupported", "ambiguous", "snippet")
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] {name:22s} lang={lang:12s} confident={int(confident)} "
          f"status={status} findings={len(f) if 'f' in dir() else '-'}")
print("ALL PASS" if ok else "REGRESSION!")
