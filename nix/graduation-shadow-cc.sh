# Shadow compiler wrapper for `graduation-real-census-*` derivations.
# Runs the stock Nixpkgs compiler so the target package configures, builds, and checks normally
# while shadowing every single-TU compile through our 100% native `gpucc-ng-cc` (`gpucc-preproc`
# -> `gpucc-ir` / `gpucc-as`) and comparing global defined ELF symbols!

real="$GPUCC_SHADOW_REAL"
log="${GPUCC_SHADOW_LOG:-${NIX_BUILD_TOP:-/tmp}/gpucc-shadow.tsv}"
cu="$GPUCC_SHADOW_COREUTILS/bin"

shadow=1
has_c=0
real_out=""
sources=()
sargs=()
lang="c"
case "$GPUCC_SHADOW_NAME" in *++) lang="c++" ;; esac

n=$#
i=1
while [ "$i" -le "$n" ]; do
  a="${!i}"
  case "$a" in
    -E | -S | -M | -MM | -fsyntax-only | @* | -) shadow=0 ;;
    -c) has_c=1 ;;
    -o)
      i=$((i + 1))
      real_out="${!i}"
      ;;
    -MF | -MT | -MQ) i=$((i + 1)) ;;
    -MD | -MMD | -MP) ;;
    -x)
      i=$((i + 1))
      sargs+=("$a" "${!i}")
      case "${!i}" in c++*) lang="c++" ;; c) lang="c" ;; assembler*) lang="asm" ;; *) shadow=0 ;; esac
      ;;
    *.c)
      sources+=("$a")
      sargs+=("$a")
      ;;
    *.cc | *.cpp | *.cxx | *.C | *.c++)
      sources+=("$a")
      sargs+=("$a")
      lang="c++"
      ;;
    *.S | *.s)
      sources+=("$a")
      sargs+=("$a")
      lang="asm"
      ;;
    *) sargs+=("$a") ;;
  esac
  i=$((i + 1))
done

if [ "$shadow" -eq 0 ] || [ "${#sources[@]}" -ne 1 ]; then
  exec "$real" "$@"
fi

src="${sources[0]}"
tmp="$("$cu/mktemp" -d "${TMPDIR:-/tmp}/gpucc-shadow.XXXXXXXX")"
"$cu/timeout" "${GPUCC_SHADOW_TIMEOUT_SECS:-120}" "$GPUCC_SHADOW_CC" "${sargs[@]}" -c -o "$tmp/shadow.o" \
  > /dev/null 2> "$tmp/err"
shadow_rc=$?

"$real" "$@" 2> "$tmp/real.err"
real_rc=$?
"$cu/cat" "$tmp/real.err" >&2

kind="tu"
case "$PWD/$src" in
  *conftest* | *CMakeScratch* | *CompilerId* | *ztest* | *TryCompile* | *CheckFunctionExists* | *CheckIncludeFile*) kind="probe" ;;
esac

detail=""
if [ "$real_rc" -eq 0 ]; then
  if [ "$shadow_rc" -eq 0 ] && [ ! -s "$tmp/shadow.o" ]; then
    verdict="no-output"
    detail="exit 0, but no object file was written"
  elif [ "$shadow_rc" -eq 0 ]; then
    verdict="ok"
    if [ "$has_c" -eq 1 ]; then
      if [ -z "$real_out" ]; then
        real_out="${src##*/}"
        real_out="${real_out%.*}.o"
      fi
      if [ -f "$real_out" ] && [ -f "$tmp/shadow.o" ]; then
        "$GPUCC_SHADOW_NM" -g --defined-only "$real_out" 2> /dev/null | "$cu/cut" -d' ' -f3 | "$cu/sort" -u > "$tmp/real.syms"
        "$GPUCC_SHADOW_NM" -g --defined-only "$tmp/shadow.o" 2> /dev/null | "$cu/cut" -d' ' -f3 | "$cu/sort" -u > "$tmp/shadow.syms"
        missing="$("$cu/comm" -23 "$tmp/real.syms" "$tmp/shadow.syms")"
        if [ -n "$missing" ]; then
          verdict="missing-symbols"
          count="$(printf '%s\n' "$missing" | "$cu/wc" -l)"
          detail="$count of $("$cu/wc" -l < "$tmp/real.syms") global symbols missing, e.g. $(printf '%s\n' "$missing" | "$cu/head" -n 3 | "$cu/tr" '\n' ' ')"
        fi
      fi
    fi
  elif [ "$shadow_rc" -eq 124 ]; then
    verdict="timeout"
  else
    verdict="fail"
  fi
else
  if [ "$shadow_rc" -eq 0 ] && [ "$has_c" -eq 0 ]; then
    verdict="uncompared"
  elif [ "$shadow_rc" -eq 0 ]; then
    verdict="accepts-invalid"
    detail="stock compiler: $("$GPUCC_SHADOW_SED" -n -e '/error/{' -e 's/^[^ ]*: \(fatal \)\?error: //' \
      -e 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g' -e 'p;q' -e '}' "$tmp/real.err" | "$cu/cut" -c1-200)"
  else
    verdict="agree-fail"
  fi
fi

if [ "$verdict" = "fail" ]; then
  detail="$("$GPUCC_SHADOW_SED" -n -e '/error/{' \
    -e 's/^[a-z0-9+._-]*: error: //' \
    -e 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g' \
    -e 'p;q' -e '}' "$tmp/err" | "$cu/cut" -c1-240)"
  [ -n "$detail" ] || detail="(exit $shadow_rc, no diagnostic)"
fi

printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$verdict" "$kind" "$lang" "$src" "$detail" "${PWD#"${NIX_BUILD_TOP:-}"}" >> "$log"
"$cu/rm" -rf "$tmp"
exit "$real_rc"
