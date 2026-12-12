#!/usr/bin/env bash
# 打印文档里引用过的框架/工具"现在是什么版本、上次发版是哪天"。
#
# 用途：季度刷新 🟡 滚动层时，先跑这个，再逐条对照正文里的版本号。
#       "多久没发版"比 star 数更能说明一个项目是否还活着。
#
# 用法:
#   bash scripts/check_versions.sh            # 人读格式
#   bash scripts/check_versions.sh --tsv      # 制表符分隔，方便粘进表格
#
# 依赖: curl + python3（只用来解析 JSON，不需要第三方库）
# 输出列: 包名 | 最新版本 | 发布日期 | 距今天数
#
# 注意: 这里查的是"最新发布版"，不含预发布（rc/beta）。PyPI 的 info.version
#       一般即为最新稳定版；若某包长期只有预发布，脚本会如实显示。

set -uo pipefail

MODE="${1:-pretty}"

# 与正文对应的清单：改文档时若新增了工具，把它加到这里
PYPI_PKGS=(
  # Agent / 编排
  langgraph llama-index haystack-ai dspy pydantic-ai agno crewai agent-framework autogen-agentchat
  # 推理与服务
  vllm sglang lmdeploy fastapi
  # 训练 / 微调
  transformers trl peft ms-swift axolotl
  # 评测 / 观测
  langfuse arize-phoenix deepeval ragas
  # 协议
  mcp
)
NPM_PKGS=(promptfoo)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP" 2>/dev/null' EXIT

fetch() { # $1=url $2=outfile [timeout]
  curl -sS --max-time "${3:-20}" -H 'Accept: application/json' "$1" -o "$2" 2>/dev/null || true
}

printf '%s\n' "${PYPI_PKGS[@]}" | while read -r pkg; do
  [ -z "$pkg" ] && continue
  f="$TMP/pypi-$pkg.json"
  fetch "https://pypi.org/pypi/$pkg/json" "$f"
done

for pkg in "${NPM_PKGS[@]}"; do
  # npm 的 /latest 端点不含发布时间，取完整元数据里的 dist-tags + time（约 3 MB，给足超时）
  # 官方源慢或不通时退回国内镜像（字段结构一致）
  out="$TMP/npm-$pkg.json"
  fetch "https://registry.npmjs.org/$pkg" "$out" 45
  if [ ! -s "$out" ]; then
    fetch "https://registry.npmmirror.com/$pkg" "$out" 45
  fi
done

python3 - "$TMP" "$MODE" <<'PY'
import json, os, sys, time

tmp, mode = sys.argv[1], sys.argv[2]
today = time.time()
rows, failed = [], []

for name in sorted(os.listdir(tmp)):
    path = os.path.join(tmp, name)
    if not os.path.getsize(path):
        failed.append(name.split("-", 1)[1].rsplit(".", 1)[0])
        continue
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        failed.append(name.split("-", 1)[1].rsplit(".", 1)[0])
        continue

    if name.startswith("pypi-"):
        pkg = name[5:-5]
        ver = d["info"]["version"]
        files = d.get("releases", {}).get(ver) or []
        ts = files[0]["upload_time_iso_8601"] if files else None
        src = "pypi"
    else:
        pkg = name[4:-5]
        ver = d.get("dist-tags", {}).get("latest", "?")
        ts = d.get("time", {}).get(ver)
        src = "npm"

    if ts:
        days = int((today - time.mktime(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S"))) // 86400)
        rows.append((pkg, ver, ts[:10], days, src))
    else:
        rows.append((pkg, ver, "—", None, src))

rows.sort(key=lambda r: (-1 if r[3] is None else -r[3]))  # 最久没发版的排前面

if mode == "--tsv":
    print("包\t版本\t发布日\t距今天数")
    for pkg, ver, date, days, _ in rows:
        print(f"{pkg}\t{ver}\t{date}\t{days if days is not None else '—'}")
else:
    print(f"{'包':22s} {'最新版本':14s} {'发布日':12s} {'距今':>6s}")
    print("-" * 60)
    for pkg, ver, date, days, _ in rows:
        age = f"{days} 天" if days is not None else "—"
        flag = ""
        if days is not None and days > 365:
            flag = "  ⚠️ 一年未发版"
        print(f"{pkg:22s} {ver:14s} {date:12s} {age:>7s}{flag}")

if failed:
    print(f"\n取不到数据（网络/包名有误）：{', '.join(sorted(set(failed)))}", file=sys.stderr)
    sys.exit(2)
PY
