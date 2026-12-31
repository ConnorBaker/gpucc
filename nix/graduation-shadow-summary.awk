# Summarise one or more `gpucc-shadow.tsv` census logs from `graduation-shadow-cc.sh`.
BEGIN {
  FS = "\t"
  OFS = "\t"
}

FNR == 1 {
  pkg = FILENAME
  sub(/^.*\//, "", pkg)
  sub(/\.tsv$/, "", pkg)
  if (!(pkg in seen_pkg)) {
    seen_pkg[pkg] = 1
    pkgs[++npkgs] = pkg
  }
}

NF >= 4 {
  verdict = $1
  kind = $2
  lang = $3
  src = $4
  detail = $5
  cwd = $6

  if (kind == "tu") {
    key = pkg SUBSEP cwd SUBSEP src SUBSEP verdict SUBSEP (verdict == "fail" ? detail : "")
    if (key in dedup) next
    dedup[key] = 1
  }

  total[pkg, kind]++
  count[pkg, kind, verdict]++
  if (verdict != "agree-fail" && verdict != "accepts-invalid" && verdict != "uncompared") {
    bylang[pkg, lang]++
    if (verdict == "ok") oklang[pkg, lang]++
  }

  if (verdict == "fail" || verdict == "timeout" || verdict == "no-output" || verdict == "missing-symbols") {
    class = detail
    if (verdict == "timeout") class = "(gpucc timed out)"
    if (verdict == "no-output") class = "exit 0 without writing an object (" lang " input)"
    if (verdict == "missing-symbols") class = "accepted, but global symbols gcc defines are missing from the object"

    if (!((kind, class) in class_seen)) {
      class_seen[kind, class] = 1
      classes[kind, ++nclass[kind]] = class
    }
    hits[kind, class, pkg]++
    hits_total[kind, class]++
    if (!((kind, class, pkg) in example)) example[kind, class, pkg] = src (verdict == "missing-symbols" ? "  [" detail "]" : "")
  }
  if (verdict == "accepts-invalid") {
    invalid[pkg] = invalid[pkg] "\n      " src "  [" detail "]"
    ninvalid[pkg]++
  }
}

function pct(a, b) {
  return b ? sprintf("%d/%d (%.0f%%)", a, b, 100 * a / b) : "0/0"
}

function report_kind(kind, title,    i, j, c, p, n, order, tmp, valid) {
  printf "\n== %s ==\n", title
  for (i = 1; i <= npkgs; i++) {
    p = pkgs[i]
    if (!total[p, kind]) {
      printf "%-8s (none)\n", p
      continue
    }
    valid = total[p, kind] - count[p, kind, "agree-fail"] - count[p, kind, "accepts-invalid"] - count[p, kind, "uncompared"]
    printf "%-8s compiles=%-4d stock-accepts=%-4d ok=%-14s missing-symbols=%-3d fail=%-4d no-output=%d timeout=%d | stock-rejects: accepts-invalid=%d agree-fail=%d uncompared=%d\n", \
      p, total[p, kind], valid, pct(count[p, kind, "ok"], valid), \
      count[p, kind, "missing-symbols"], count[p, kind, "fail"], count[p, kind, "no-output"], count[p, kind, "timeout"], \
      count[p, kind, "accepts-invalid"], count[p, kind, "agree-fail"], count[p, kind, "uncompared"]
  }

  n = nclass[kind]
  for (i = 1; i <= n; i++) {
    c = classes[kind, i]
    npk[c] = 0
    for (j = 1; j <= npkgs; j++) if (hits[kind, c, pkgs[j]]) npk[c]++
    order[i] = c
  }
  for (i = 1; i <= n; i++)
    for (j = i + 1; j <= n; j++)
      if (npk[order[j]] > npk[order[i]] || (npk[order[j]] == npk[order[i]] && hits_total[kind, order[j]] > hits_total[kind, order[i]])) {
        tmp = order[i]; order[i] = order[j]; order[j] = tmp
      }

  printf "\n-- %s: gpucc-ng failure classes, ranked by packages hit (then compiles hit) --\n", title
  for (i = 1; i <= n; i++) {
    c = order[i]
    printf "%2d. [%d pkg, %d compiles] %s\n", i, npk[c], hits_total[kind, c], c
    for (j = 1; j <= npkgs; j++) {
      p = pkgs[j]
      if (hits[kind, c, p]) printf "      %-10s %4d   e.g. %s\n", p, hits[kind, c, p], example[kind, c, p]
    }
  }
}

END {
  printf "== stock-accepted compiles gpucc-ng also accepts with a symbol-complete object, by language ==\n"
  for (i = 1; i <= npkgs; i++) {
    p = pkgs[i]
    printf "%-8s c %-16s c++ %-16s asm %s\n", p, pct(oklang[p, "c"], bylang[p, "c"]), pct(oklang[p, "c++"], bylang[p, "c++"]), pct(oklang[p, "asm"], bylang[p, "asm"])
  }
  report_kind("tu", "package translation units")
  report_kind("probe", "configure / CMake probes")
}
