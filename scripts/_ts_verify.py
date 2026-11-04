# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
import importlib.util
spec = importlib.util.spec_from_file_location("tc", "/root/autodl-tmp/scripts/a2_toolcheck.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

SNIPPETS = {
"next_middleware": '''import { cookies } from "next/headers"

export default clerkMiddleware(async (auth, req: NextRequest) => {
  const { sessionClaims } = await auth()
  const cookieStore = await cookies()
  const tempMyField = cookieStore.get('temp-myField')?.value
  const isMyFieldTrue = tempMyField || sessionClaims?.metadata?.myField
});
''',
"next_post": '''export async function POST(request: Request, { params }: { params: Promise<{ unit_id: string }> }) {

  return new Response("ok");
}
''',
}
for name, code in SNIPPETS.items():
    for g in ("tsx", "typescript", "javascript"):
        rows = tc._ts_error_rows(tc._ts_parser(g), code)
        print(name, g, "OK" if rows is None else sorted(rows))
