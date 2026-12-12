#!/usr/bin/env bash
# 批量检查仓库内所有 http(s) 链接的存活状态。
#
# 用法:
#   bash scripts/check_links.sh                    # 检查全部 markdown
#   bash scripts/check_links.sh README.md 03-*.md  # 只检查指定文件
#   REPORT=report.md bash scripts/check_links.sh   # 同时写一份报告
#
# 判定分级:
#   2xx/3xx           → OK
#   401/403/429       → BLOCKED（反爬/需登录，通常不是失效）
#   404/410/451       → DEAD（真失效）→ 退出码 1
#   000/5xx（重试后） → ERROR（网络受限或服务端故障）→ 退出码 2
#
# 可用环境变量:
#   TIMEOUT=20 RETRIES=2 PARALLEL=8 REPORT=path
#   EXCLUDE='regex'  跳过匹配的 URL（如示例域名 attacker\.example）
#
# 国内环境先设代理:
#   export https_proxy=http://127.0.0.1:7890 http_proxy=$https_proxy
#
# 实现说明（2026-12 重写）:
#   - 不再使用 `export -f` + `xargs -P`：Git Bash 下环境块过大会让 xargs
#     报 "environment is too large for exec" 且静默零检查（假绿）。
#     现改为 bash 内建后台任务并发，每条链接写独立结果文件后合并。
#   - 链接提取先把 [文字](url) 归一为裸 url，避免把"链接文字本身是 URL"
#     的写法抽出畸形假链接。
#   - 强校验：实际探测条数必须等于抽取条数，否则视为体检失败（exit 2），
#     杜绝"一条没查却报全绿"。

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILES=("$@")
if [ ${#FILES[@]} -eq 0 ]; then
  mapfile -t FILES < <(find "$ROOT" -name '*.md' -not -path '*/.git/*' -not -path '*/node_modules/*')
fi

TIMEOUT="${TIMEOUT:-20}"
RETRIES="${RETRIES:-2}"
PARALLEL="${PARALLEL:-8}"
REPORT="${REPORT:-}"
EXCLUDE="${EXCLUDE:-}"
UA="Mozilla/5.0 (compatible; llm-roadmap-link-checker/1.1)"

# --ssl-no-revoke 仅 Schannel（Windows curl）支持；Linux CI 上不能传
CURL_EXTRA=()
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) CURL_EXTRA+=(--ssl-no-revoke) ;;
esac

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/results"

# ---------- 抽取链接 ----------
# 1) markdown 链接 [文字](目标) → 只留目标（防止链接文字里的 URL 被当成独立链接）
# 2) 去反引号，按字符类截断空格/括号/引号，去掉行尾标点
cat "${FILES[@]}" 2>/dev/null \
  | tr -d '\000' \
  | sed -E 's/\[[^][]*\]\(([^()[:space:]]+)\)/ \1 /g' \
  | tr '`' ' ' \
  | grep -oE "https?://[^ )<>\"']+" \
  | sed -E "s/[.,;:!?\"']+$//" \
  | grep -vE '^(https?://127\.0\.0\.1|https?://localhost)' \
  | { if [ -n "$EXCLUDE" ]; then grep -vE "$EXCLUDE"; else cat; fi; } \
  | sort -u > "$work/urls.txt"

total=$(wc -l < "$work/urls.txt" | tr -d ' ')
echo "待检查链接: ${total} 条（超时 ${TIMEOUT}s，重试 ${RETRIES}，并发 ${PARALLEL}）"
echo

if [ "${total:-0}" -eq 0 ]; then
  echo "::error::未抽取到任何链接，视为体检失败（文件列表或提取逻辑异常）"
  exit 2
fi

# ---------- 探测（bash 内建并发，逐条独立结果文件） ----------
i=0
while IFS= read -r url; do
  i=$((i+1))
  idx=$(printf '%05d' "$i")
  (
    attempt=1
    code=000
    while [ "$attempt" -le "$RETRIES" ]; do
      code=$(curl -sS -o /dev/null -L --max-time "$TIMEOUT" \
        -A "$UA" "${CURL_EXTRA[@]}" \
        -w '%{http_code}' "$url" 2>/dev/null) || code="000"
      case "$code" in
        2??|3??) break ;;
      esac
      attempt=$((attempt+1))
      [ "$attempt" -le "$RETRIES" ] && sleep 1
    done
    printf '%s\t%s\n' "$code" "$url" > "$work/results/$idx.tsv"
  ) &
  if [ $((i % PARALLEL)) -eq 0 ]; then wait; fi
done < "$work/urls.txt"
wait

cat "$work/results/"*.tsv > "$work/results.tsv" 2>/dev/null || : > "$work/results.tsv"
checked=$(wc -l < "$work/results.tsv" | tr -d ' ')

# ---------- 完整性断言（防假绿） ----------
if [ "${checked:-0}" -ne "$total" ]; then
  echo "::error::体检不完整：抽取 ${total} 条，实际探测 ${checked:-0} 条。结果不可信，按失败处理。"
  exit 2
fi

# ---------- 分类 ----------
awk -F'\t' '{
  c = $1
  if (c ~ /^[23]/)                    print "OK\t" $2
  else if (c ~ /^(401|403|429)$/)     print "BLOCKED\t" $2
  else if (c ~ /^(404|410|451)$/)     print "DEAD\t" $2
  else                                print "ERROR\t" $2
}' "$work/results.tsv" | sort > "$work/classified.tsv"

print_report() {
  echo "== 汇总 =="
  cut -f1 "$work/classified.tsv" | sort | uniq -c | awk '{printf "  %-8s %s\n", $2, $1}'
  echo
  for kind in DEAD ERROR BLOCKED; do
    n=$(grep -c "^${kind}	" "$work/classified.tsv" 2>/dev/null || true)
    [ "${n:-0}" -eq 0 ] && continue
    echo "== ${kind}（${n} 条）=="
    grep "^${kind}	" "$work/classified.tsv" | cut -f2 | sed 's/^/  /'
    echo
  done
  echo "说明：BLOCKED 多为反爬/需登录，通常不是真失效；ERROR 多为网络受限或服务端 5xx。"
  echo "完整性：抽取 ${total} 条，实际探测 ${checked} 条。"
}

if [ -n "$REPORT" ]; then
  print_report > "$REPORT"
fi
print_report

dead=$(grep -c "^DEAD	" "$work/classified.tsv" 2>/dev/null || true)
errs=$(grep -c "^ERROR	" "$work/classified.tsv" 2>/dev/null || true)

echo
echo "结论：DEAD=${dead:-0}  ERROR=${errs:-0}  总计 ${total} 条（全部实际探测）"
[ "${dead:-0}" -gt 0 ] && exit 1
[ "${errs:-0}" -gt 0 ] && exit 2
exit 0