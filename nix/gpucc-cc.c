#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef DEFAULT_GPUCC_BIN
#define DEFAULT_GPUCC_BIN "gpucc"
#endif
#ifndef DEFAULT_GPUCC_CLIENT_BIN
#define DEFAULT_GPUCC_CLIENT_BIN "gpucc-client"
#endif
#ifndef DEFAULT_GPUCC_INC_DIR
#define DEFAULT_GPUCC_INC_DIR ""
#endif
#ifndef DEFAULT_TARGET_CC
#define DEFAULT_TARGET_CC "cc"
#endif
#ifndef DEFAULT_TARGET_RAW_CC
#define DEFAULT_TARGET_RAW_CC DEFAULT_TARGET_CC
#endif
#ifndef DEFAULT_TARGET_AS
#define DEFAULT_TARGET_AS "as"
#endif
#ifndef DEFAULT_TARGET_AR
#define DEFAULT_TARGET_AR "ar"
#endif
#ifndef DEFAULT_TARGET_RANLIB
#define DEFAULT_TARGET_RANLIB "ranlib"
#endif
#ifndef DEFAULT_LIBC_INC_DIR
#define DEFAULT_LIBC_INC_DIR ""
#endif
#ifndef DEFAULT_LINUX_INC_DIR
#define DEFAULT_LINUX_INC_DIR ""
#endif
#ifndef TARGET_TRIPLE
#define TARGET_TRIPLE "x86_64-unknown-linux-gnu"
#endif
#ifndef COMPAT_GCC_VERSION
#define COMPAT_GCC_VERSION "13.3.0"
#endif

#define MAX_RSP_EXPANDED_ARGS 262144u
#define MAX_RSP_FILE_OPENS    4096u
#define MAX_RSP_NEST_DEPTH    64

typedef struct {
    char **items;
    size_t len;
    size_t cap;
} StrVec;

typedef struct {
    dev_t dev;
    ino_t ino;
} RspFrame;

static void sv_init(StrVec *v) {
    v->items = NULL;
    v->len = 0;
    v->cap = 0;
}

static char *xstrdup(const char *s) {
    char *p = strdup(s ? s : "");
    if (!p) {
        fprintf(stderr, "gpucc-cc: out of memory\n");
        _exit(1);
    }
    return p;
}

static char *xasprintf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static char *xasprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *out = NULL;
    int r = vasprintf(&out, fmt, ap);
    va_end(ap);
    if (r < 0 || !out) {
        fprintf(stderr, "gpucc-cc: out of memory\n");
        _exit(1);
    }
    return out;
}

static void sv_push_owned(StrVec *v, char *owned) {
    if (v->len + 1 >= v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 32;
        char **nitems = (char **)realloc(v->items, ncap * sizeof(char *));
        if (!nitems) {
            fprintf(stderr, "gpucc-cc: out of memory\n");
            _exit(1);
        }
        v->items = nitems;
        v->cap = ncap;
    }
    v->items[v->len++] = owned;
    v->items[v->len] = NULL;
}

static void sv_push(StrVec *v, const char *s) {
    sv_push_owned(v, xstrdup(s));
}

static void sv_push2(StrVec *v, const char *a, const char *b) {
    sv_push(v, a);
    sv_push(v, b);
}

static bool sv_contains(const StrVec *v, const char *s) {
    for (size_t i = 0; i < v->len; i++) {
        if (strcmp(v->items[i], s) == 0) return true;
    }
    return false;
}

static bool has_prefix(const char *s, const char *pfx) {
    return strncmp(s, pfx, strlen(pfx)) == 0;
}

static bool has_suffix(const char *s, const char *sfx) {
    size_t sl = strlen(s), xl = strlen(sfx);
    return sl >= xl && strcmp(s + sl - xl, sfx) == 0;
}

static bool is_dir(const char *p) {
    if (!p || !p[0]) return false;
    struct stat st;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return true;
    if (is_dir(dir)) return true;
    char *tmp = xstrdup(dir);
    size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (!is_dir(tmp) && mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                free(tmp);
                return false;
            }
            *p = '/';
        }
    }
    bool ok = is_dir(tmp) || mkdir(tmp, 0755) == 0 || errno == EEXIST;
    free(tmp);
    return ok;
}

// ============================================================
// Global Temp File / Directory Registry (cleaned on all exit paths)
// ============================================================
static StrVec g_temp_files;
static StrVec g_temp_dirs;

static void register_temp_file(const char *path) {
    sv_push(&g_temp_files, path);
}

static void register_temp_dir(const char *path) {
    sv_push(&g_temp_dirs, path);
}

static void cleanup_all_temps(void) {
    for (size_t i = g_temp_files.len; i > 0; i--) {
        unlink(g_temp_files.items[i - 1]);
    }
    for (size_t i = g_temp_dirs.len; i > 0; i--) {
        rmdir(g_temp_dirs.items[i - 1]);
    }
}

static const char *get_tmpdir(void) {
    const char *t = getenv("TMPDIR");
    return (t && t[0]) ? t : "/tmp";
}

// ============================================================
// Cycle-Safe, Budget-Bounded GNU libiberty @response Expansion
// ============================================================
static bool g_rsp_quiet = false;

static bool expand_response_file(
    const char *path,
    StrVec *out,
    RspFrame *stack,
    int depth,
    size_t *open_count);

static bool push_or_expand_arg(
    const char *arg,
    StrVec *out,
    RspFrame *stack,
    int depth,
    size_t *open_count)
{
    if (arg[0] == '@' && arg[1] != '\0') {
        int fd = open(arg + 1, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            close(fd);
            return expand_response_file(arg + 1, out, stack, depth, open_count);
        }
    }
    if (out->len >= MAX_RSP_EXPANDED_ARGS) {
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: @response file expansion exceeded maximum argument limit (%u)\n",
                    MAX_RSP_EXPANDED_ARGS);
        }
        return false;
    }
    sv_push(out, arg);
    return true;
}

static bool expand_response_file(
    const char *path,
    StrVec *out,
    RspFrame *stack,
    int depth,
    size_t *open_count)
{
    if (depth >= MAX_RSP_NEST_DEPTH) {
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: @response file nesting depth exceeded (%d) at '%s'\n",
                    MAX_RSP_NEST_DEPTH, path);
        }
        return false;
    }
    if (++(*open_count) > MAX_RSP_FILE_OPENS) {
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: @response file inclusion count limit exceeded (%u)\n",
                    MAX_RSP_FILE_OPENS);
        }
        return false;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: cannot open response file '%s': %s\n", path, strerror(errno));
        }
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: cannot stat response file '%s'\n", path);
        }
        return false;
    }
    for (int k = 0; k < depth; k++) {
        if (stack[k].dev == st.st_dev && stack[k].ino == st.st_ino) {
            close(fd);
            if (!g_rsp_quiet) {
                fprintf(stderr, "gpucc-cc: error: cyclic @response file inclusion detected in '%s'\n", path);
            }
            return false;
        }
    }
    if (st.st_size > (64LL << 20)) {
        close(fd);
        if (!g_rsp_quiet) {
            fprintf(stderr, "gpucc-cc: error: @response file '%s' exceeds 64 MiB limit\n", path);
        }
        return false;
    }

    size_t cap = (st.st_size > 0) ? ((size_t)st.st_size + 1) : 4096;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); _exit(1); }
    size_t rd = 0;
    while (true) {
        if (rd + 4096 > cap) {
            cap *= 2;
            if (cap > (64ULL << 20) + 8192) {
                free(buf);
                close(fd);
                fprintf(stderr, "gpucc-cc: error: @response file '%s' exceeds 64 MiB limit\n", path);
                return false;
            }
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); _exit(1); }
            buf = nb;
        }
        ssize_t n = read(fd, buf + rd, cap - rd - 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return false;
        }
        if (n == 0) break;
        rd += (size_t)n;
    }
    close(fd);
    buf[rd] = '\0';

    stack[depth].dev = st.st_dev;
    stack[depth].ino = st.st_ino;

    char *tok = (char *)malloc(rd + 1);
    if (!tok) { free(buf); _exit(1); }

    size_t i = 0;
    while (i < rd) {
        while (i < rd && isspace((unsigned char)buf[i])) i++;
        if (i >= rd) break;

        size_t tlen = 0;
        bool in_sq = false, in_dq = false;
        while (i < rd) {
            char c = buf[i];
            if (in_sq) {
                // GNU libiberty buildargv(): backslash escapes next char inside single quotes (\' -> ', \\ -> \)
                if (c == '\\' && i + 1 < rd) {
                    tok[tlen++] = buf[++i];
                    i++;
                } else if (c == '\'') {
                    in_sq = false;
                    i++;
                } else {
                    tok[tlen++] = c;
                    i++;
                }
            } else if (in_dq) {
                if (c == '\\' && i + 1 < rd) {
                    tok[tlen++] = buf[++i];
                    i++;
                } else if (c == '"') {
                    in_dq = false;
                    i++;
                } else {
                    tok[tlen++] = c;
                    i++;
                }
            } else {
                if (isspace((unsigned char)c)) {
                    break;
                } else if (c == '\'') {
                    in_sq = true;
                    i++;
                } else if (c == '"') {
                    in_dq = true;
                    i++;
                } else if (c == '\\' && i + 1 < rd) {
                    tok[tlen++] = buf[++i];
                    i++;
                } else {
                    tok[tlen++] = c;
                    i++;
                }
            }
        }
        tok[tlen] = '\0';
        if (!push_or_expand_arg(tok, out, stack, depth + 1, open_count)) {
            free(tok);
            free(buf);
            return false;
        }
    }

    free(tok);
    free(buf);
    return true;
}

static pid_t spawn_subproc(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) {
        perror("gpucc-cc: fork");
        return -1;
    }
    if (pid == 0) {
        execvp(argv[0], argv);
        fprintf(stderr, "gpucc-cc: failed to exec %s: %s\n", argv[0], strerror(errno));
        _exit(127);
    }
    return pid;
}

static int wait_subproc(pid_t pid) {
    if (pid < 0) return 1;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        return 1;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}

static int run_subproc(char *const argv[]) {
    return wait_subproc(spawn_subproc(argv));
}

static bool probe_unix_socket(const char *sock_path) {
    if (!sock_path || !sock_path[0]) return false;
    struct sockaddr_un addr;
    size_t slen = strlen(sock_path);
    if (slen >= sizeof(addr.sun_path)) return false;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);
    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    close(fd);
    return rc == 0;
}

static bool has_nvidia_device(void) {
    return access("/dev/nvidiactl", R_OK) == 0 || access("/dev/nvidia0", R_OK) == 0;
}

static char *stem_of(const char *path) {
    const char *slash = strrchr(path, '/');
    const char *base = slash ? slash + 1 : path;
    const char *dot = strrchr(base, '.');
    size_t len = (dot && dot > base) ? (size_t)(dot - base) : strlen(base);
    char *out = (char *)malloc(len + 1);
    if (!out) _exit(1);
    memcpy(out, base, len);
    out[len] = '\0';
    return out;
}

static char *obj_rel_name_for(const StrVec *inputs, size_t idx) {
    char *st_i = stem_of(inputs->items[idx]);
    size_t dup_cnt = 0;
    for (size_t j = 0; j < inputs->len; j++) {
        char *st_j = stem_of(inputs->items[j]);
        if (strcmp(st_i, st_j) == 0) dup_cnt++;
        free(st_j);
    }
    char *rel = (dup_cnt > 1) ? xasprintf("%04zu_%s.o", idx, st_i) : xasprintf("%s.o", st_i);
    free(st_i);
    return rel;
}

static char *dep_rel_name_for(const StrVec *inputs, size_t idx) {
    char *st_i = stem_of(inputs->items[idx]);
    size_t dup_cnt = 0;
    for (size_t j = 0; j < inputs->len; j++) {
        char *st_j = stem_of(inputs->items[j]);
        if (strcmp(st_i, st_j) == 0) dup_cnt++;
        free(st_j);
    }
    char *rel = (dup_cnt > 1) ? xasprintf("%04zu_%s.d", idx, st_i) : xasprintf("%s.d", st_i);
    free(st_i);
    return rel;
}

static char *default_dep_path(
    const char *out_file,
    const char *out_dir,
    const StrVec *c_inputs,
    size_t idx)
{
    if (out_dir && out_dir[0]) {
        char *drel = dep_rel_name_for(c_inputs, idx);
        size_t dl = strlen(out_dir);
        char *res = (out_dir[dl - 1] == '/') ? xasprintf("%s%s", out_dir, drel) : xasprintf("%s/%s", out_dir, drel);
        free(drel);
        return res;
    }
    if (out_file && out_file[0] && c_inputs->len == 1) {
        const char *slash = strrchr(out_file, '/');
        const char *dot = strrchr(out_file, '.');
        size_t base_len = (dot && (!slash || dot > slash)) ? (size_t)(dot - out_file) : strlen(out_file);
        return xasprintf("%.*s.d", (int)base_len, out_file);
    }
    return dep_rel_name_for(c_inputs, idx);
}

static char *default_dep_target(
    const char *out_file,
    const char *out_dir,
    const StrVec *c_inputs,
    size_t idx,
    bool compile_only)
{
    if (out_dir && out_dir[0]) {
        char *orel = obj_rel_name_for(c_inputs, idx);
        size_t dl = strlen(out_dir);
        char *res = (out_dir[dl - 1] == '/') ? xasprintf("%s%s", out_dir, orel) : xasprintf("%s/%s", out_dir, orel);
        free(orel);
        return res;
    }
    if (out_file && out_file[0]) {
        if (!compile_only || c_inputs->len == 1) {
            return xstrdup(out_file);
        }
    }
    char *st = stem_of(c_inputs->items[idx]);
    char *res = xasprintf("%s.o", st);
    free(st);
    return res;
}

static bool is_gpucc_zero_arg_flag(const char *a) {
    return strcmp(a, "--profile") == 0 ||
           has_prefix(a, "--arch=") ||
           strcmp(a, "--client") == 0 ||
           strcmp(a, "--daemon") == 0 ||
           strcmp(a, "--daemon-stop") == 0 ||
           has_prefix(a, "--batch-size=") ||
           has_prefix(a, "--daemon-sock=") ||
           has_prefix(a, "--outdir=") ||
           has_prefix(a, "--emit-archive=");
}

static bool is_gpucc_two_arg_flag(const char *a) {
    return strcmp(a, "--outdir") == 0 ||
           strcmp(a, "--emit-archive") == 0 ||
           strcmp(a, "--batch-size") == 0 ||
           strcmp(a, "--daemon-sock") == 0;
}

static void append_gcc_filtered_args(const StrVec *src, StrVec *dst) {
    bool after_dd = false;
    for (size_t i = 0; i < src->len; i++) {
        const char *a = src->items[i];
        if (!after_dd && strcmp(a, "--") == 0) {
            after_dd = true;
            sv_push(dst, a);
            continue;
        }
        if (!after_dd) {
            if (is_gpucc_zero_arg_flag(a)) continue;
            if (is_gpucc_two_arg_flag(a)) {
                if (i + 1 < src->len) i++;
                continue;
            }
        }
        sv_push(dst, a);
    }
}

static bool is_c_dialect_flag(const char *a) {
    return strcmp(a, "-fms-extensions") == 0 ||
           strcmp(a, "-fno-ms-extensions") == 0 ||
           strcmp(a, "-fplan9-extensions") == 0 ||
           strcmp(a, "-fgnu89-inline") == 0 ||
           strcmp(a, "-fshort-enums") == 0 ||
           strcmp(a, "-fno-short-enums") == 0 ||
           strcmp(a, "-fshort-wchar") == 0 ||
           strcmp(a, "-fno-short-wchar") == 0 ||
           strcmp(a, "-funsigned-char") == 0 ||
           strcmp(a, "-fsigned-char") == 0 ||
           strcmp(a, "-pthread") == 0 ||
           strcmp(a, "-undef") == 0 ||
           strcmp(a, "-ansi") == 0 ||
           strcmp(a, "-trigraphs") == 0 ||
           strcmp(a, "-fdollars-in-identifiers") == 0 ||
           strcmp(a, "-fno-dollars-in-identifiers") == 0 ||
           strcmp(a, "-fcommon") == 0 ||
           strcmp(a, "-fno-common") == 0;
}

// Takes an extra argument in GCC/Clang driver CLI that must not be mistaken for an input file
static bool is_two_arg_ignored_flag(const char *a) {
    static const char *const FLAGS[] = {
        "-B", "-target", "--target", "-arch", "--param", "-aux-info",
        "-Xpreprocessor", "-Xassembler", "-Xlinker", "-z", "-rpath",
        "-soname", "-T", "-u", "-e", "--sysroot", "-isysroot",
        "-imultilib", "-iprefix", "-iwithprefix", "-iwithprefixbefore",
        "-wrapper", "-specs", "-MF", "-MT", "-MQ", "--daemon-sock"
    };
    for (size_t i = 0; i < sizeof(FLAGS) / sizeof(FLAGS[0]); i++) {
        if (strcmp(a, FLAGS[i]) == 0) return true;
    }
    return false;
}

static bool has_user_macro_def(const StrVec *flags, const char *macro_name) {
    size_t mlen = strlen(macro_name);
    for (size_t i = 0; i < flags->len; i++) {
        const char *f = flags->items[i];
        const char *body = NULL;
        if (strcmp(f, "-D") == 0 || strcmp(f, "-U") == 0) {
            if (i + 1 < flags->len) body = flags->items[++i];
        } else if (has_prefix(f, "-D") || has_prefix(f, "-U")) {
            body = f + 2;
        }
        if (body && strncmp(body, macro_name, mlen) == 0 &&
            (body[mlen] == '\0' || body[mlen] == '=')) {
            return true;
        }
    }
    return false;
}

static void push_c11_compat_flags(StrVec *cmd, const StrVec *cpp_extra_flags, bool user_has_std) {
    if (!user_has_std) {
        sv_push(cmd, "-std=gnu11");
    }
    if (!has_user_macro_def(cpp_extra_flags, "__STDC_NO_ATOMICS__")) {
        sv_push(cmd, "-D__STDC_NO_ATOMICS__=1");
    }
    if (!has_user_macro_def(cpp_extra_flags, "__STDC_NO_COMPLEX__")) {
        sv_push(cmd, "-D__STDC_NO_COMPLEX__=1");
    }
    if (!has_user_macro_def(cpp_extra_flags, "__STDC_NO_THREADS__")) {
        sv_push(cmd, "-D__STDC_NO_THREADS__=1");
    }
}

static void unlink_gpucc_outputs_on_failure(
    bool do_link,
    const char *link_tmpdir,
    const char *out_file,
    const char *out_dir,
    const char *emit_archive,
    const StrVec *c_inputs)
{
    if (emit_archive && emit_archive[0]) {
        unlink(emit_archive);
    }
    if (!do_link && out_file && out_file[0] && c_inputs->len == 1) {
        unlink(out_file);
        return;
    }
    const char *dir = do_link ? link_tmpdir : out_dir;
    for (size_t i = 0; i < c_inputs->len; i++) {
        if (dir && dir[0]) {
            char *rel = obj_rel_name_for(c_inputs, i);
            size_t dl = strlen(dir);
            char *p = (dir[dl - 1] == '/') ? xasprintf("%s%s", dir, rel) : xasprintf("%s/%s", dir, rel);
            unlink(p);
            free(p);
            free(rel);
        } else {
            const char *src = c_inputs->items[i];
            const char *slash = strrchr(src, '/');
            const char *dot = strrchr(src, '.');
            char *p = (dot && (!slash || dot > slash))
                          ? xasprintf("%.*s.o", (int)(dot - src), src)
                          : xasprintf("%s.o", src);
            unlink(p);
            free(p);
        }
    }
}

int main(int argc, char **argv) {
    sv_init(&g_temp_files);
    sv_init(&g_temp_dirs);
    atexit(cleanup_all_temps);

    const char *gpucc_bin = getenv("GPUCC_BIN");
    if (!gpucc_bin || !gpucc_bin[0]) gpucc_bin = DEFAULT_GPUCC_BIN;

    const char *gpucc_client_bin = getenv("GPUCC_CLIENT_BIN");
    if (!gpucc_client_bin || !gpucc_client_bin[0]) gpucc_client_bin = DEFAULT_GPUCC_CLIENT_BIN;

    const char *target_cc = getenv("GPUCC_TARGET_CC");
    if (!target_cc || !target_cc[0]) target_cc = DEFAULT_TARGET_CC;

    const char *target_raw_cc_env = getenv("GPUCC_TARGET_RAW_CC");
    const char *target_raw_cc = (target_raw_cc_env && target_raw_cc_env[0])
                                    ? target_raw_cc_env
                                    : ((getenv("GPUCC_TARGET_CC") && getenv("GPUCC_TARGET_CC")[0])
                                           ? target_cc
                                           : DEFAULT_TARGET_RAW_CC);

    const char *target_as = getenv("GPUCC_AS");
    if (!target_as || !target_as[0]) target_as = DEFAULT_TARGET_AS;

    const char *target_ar = getenv("GPUCC_AR");
    if (!target_ar || !target_ar[0]) target_ar = DEFAULT_TARGET_AR;

    setenv("GPUCC_AS", target_as, 0);
    setenv("GPUCC_CC", target_cc, 0);

    const char *prog_base = strrchr(argv[0], '/');
    prog_base = prog_base ? prog_base + 1 : argv[0];
    if (strcmp(prog_base, "expand-response-params") == 0) {
        // Drop-in cycle-safe & DAG-bomb-guarded replacement for Nixpkgs expand-response-params!
        // Emits NUL-separated expanded tokens on valid input; on cycle/bomb, echoes raw argv NUL-separated
        // so cc-wrapper.sh finishes in <2ms and forwards the offending @file directly to gpucc-cc to fail cleanly.
        g_rsp_quiet = true;
        StrVec exp;
        sv_init(&exp);
        RspFrame estack[MAX_RSP_NEST_DEPTH];
        size_t eopens = 0;
        bool ok = true;
        for (int i = 1; i < argc; i++) {
            if (!push_or_expand_arg(argv[i], &exp, estack, 0, &eopens)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (size_t i = 0; i < exp.len; i++) {
                fwrite(exp.items[i], 1, strlen(exp.items[i]) + 1, stdout);
            }
        } else {
            for (int i = 1; i < argc; i++) {
                fwrite(argv[i], 1, strlen(argv[i]) + 1, stdout);
            }
        }
        fflush(stdout);
        return 0;
    }
    bool invoked_as_cpp = has_suffix(prog_base, "cpp");

    // Expand @response files safely (cycle-checked + budget-bounded)
    StrVec args;
    sv_init(&args);
    RspFrame rsp_stack[MAX_RSP_NEST_DEPTH];
    size_t rsp_open_count = 0;
    for (int i = 1; i < argc; i++) {
        if (!push_or_expand_arg(argv[i], &args, rsp_stack, 0, &rsp_open_count)) {
            return 1;
        }
    }

    // Direct daemon control pass-through
    bool direct_daemon_ctrl = false;
    for (size_t i = 0; i < args.len; i++) {
        if (strcmp(args.items[i], "--daemon") == 0 || strcmp(args.items[i], "--daemon-stop") == 0) {
            direct_daemon_ctrl = true;
            break;
        }
    }
    if (direct_daemon_ctrl) {
        StrVec dcmd;
        sv_init(&dcmd);
        sv_push(&dcmd, gpucc_bin);
        for (size_t i = 0; i < args.len; i++) sv_push(&dcmd, args.items[i]);
        return run_subproc(dcmd.items);
    }

    // Fast-path introspection / probe flags (zero GPU access needed!)
    bool flag_dumpmachine = false;
    bool flag_dumpversion = false;
    bool flag_version = false;
    bool flag_v = false;
    bool flag_help = false;
    bool flag_print_inc = false;
    bool delegate_query_to_target_cc = false;

    for (size_t i = 0; i < args.len; i++) {
        const char *a = args.items[i];
        if (strcmp(a, "-dumpmachine") == 0) flag_dumpmachine = true;
        else if (strcmp(a, "-dumpversion") == 0 || strcmp(a, "-dumpfullversion") == 0) flag_dumpversion = true;
        else if (strcmp(a, "--version") == 0) flag_version = true;
        else if (strcmp(a, "-v") == 0) flag_v = true;
        else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) flag_help = true;
        else if (strcmp(a, "-print-file-name=include") == 0 && is_dir(DEFAULT_GPUCC_INC_DIR)) {
            flag_print_inc = true;
        }
        else if (strcmp(a, "-print-search-dirs") == 0 ||
                 strcmp(a, "-print-libgcc-file-name") == 0 ||
                 strcmp(a, "-print-multi-directory") == 0 ||
                 strcmp(a, "-print-multi-lib") == 0 ||
                 strcmp(a, "-print-multi-os-directory") == 0 ||
                 strcmp(a, "-print-sysroot") == 0 ||
                 has_prefix(a, "-print-prog-name=") ||
                 has_prefix(a, "-print-file-name=") ||
                 has_prefix(a, "--print-")) {
            delegate_query_to_target_cc = true;
        }
    }

    if (flag_dumpmachine) {
        printf("%s\n", TARGET_TRIPLE);
        return 0;
    }
    if (flag_dumpversion) {
        printf("%s\n", COMPAT_GCC_VERSION);
        return 0;
    }
    if (flag_version) {
        printf("gpucc-cc (GCC-compatible GPU C compiler driver, target %s) %s\n",
               TARGET_TRIPLE, COMPAT_GCC_VERSION);
        printf("Copyright (C) 2026 gpucc contributors (MIT License)\n");
        return 0;
    }
    if (flag_print_inc) {
        printf("%s\n", DEFAULT_GPUCC_INC_DIR);
        return 0;
    }
    if (delegate_query_to_target_cc) {
        StrVec qcmd;
        sv_init(&qcmd);
        sv_push(&qcmd, target_cc);
        append_gcc_filtered_args(&args, &qcmd);
        return run_subproc(qcmd.items);
    }

    // Parse compilation, dependency, preprocessor, and linker options
    bool mode_E = invoked_as_cpp;
    bool mode_S = false;
    bool mode_c = false;
    bool mode_M = false;
    bool mode_MM = false;
    bool mode_MD = false;
    bool mode_MMD = false;
    bool mode_MP = false;
    bool nostdinc = false;
    bool nobuiltininc = false;
    bool user_has_std = false;
    bool force_client = false;
    const char *cli_daemon_sock = NULL;
    const char *dep_mf = NULL;
    StrVec dep_mt_flags;
    sv_init(&dep_mt_flags);

    const char *out_file = NULL;
    const char *out_dir = NULL;
    const char *emit_archive = NULL;
    const char *cur_lang = NULL;

    StrVec inc_quote_and_I;
    StrVec inc_isystem;
    StrVec inc_idirafter;
    StrVec cpp_extra_flags;
    StrVec gpucc_extra_flags;
    StrVec link_all_flags;
    StrVec c_inputs;
    StrVec asm_inputs;
    StrVec cxx_inputs;
    StrVec link_inputs;

    sv_init(&inc_quote_and_I);
    sv_init(&inc_isystem);
    sv_init(&inc_idirafter);
    sv_init(&cpp_extra_flags);
    sv_init(&gpucc_extra_flags);
    sv_init(&link_all_flags);
    sv_init(&c_inputs);
    sv_init(&asm_inputs);
    sv_init(&cxx_inputs);
    sv_init(&link_inputs);

    bool after_double_dash = false;
    for (size_t i = 0; i < args.len; i++) {
        const char *a = args.items[i];
        if (!after_double_dash && strcmp(a, "--") == 0) {
            after_double_dash = true;
            continue;
        }

        if (!after_double_dash && a[0] == '-' && a[1] != '\0') {
            if (strcmp(a, "-E") == 0) { mode_E = true; }
            else if (strcmp(a, "-S") == 0) { mode_S = true; }
            else if (strcmp(a, "-c") == 0) { mode_c = true; }
            else if (strcmp(a, "-M") == 0) { mode_M = true; }
            else if (strcmp(a, "-MM") == 0) { mode_MM = true; }
            else if (strcmp(a, "-MD") == 0) { mode_MD = true; }
            else if (strcmp(a, "-MMD") == 0) { mode_MMD = true; }
            else if (strcmp(a, "-MP") == 0) { mode_MP = true; }
            else if (strcmp(a, "-MF") == 0 && i + 1 < args.len) { dep_mf = args.items[++i]; }
            else if (has_prefix(a, "-MF") && a[3] != '\0') { dep_mf = a + 3; }
            else if ((strcmp(a, "-MT") == 0 || strcmp(a, "-MQ") == 0) && i + 1 < args.len) {
                sv_push2(&dep_mt_flags, a, args.items[++i]);
            }
            else if ((has_prefix(a, "-MT") || has_prefix(a, "-MQ")) && a[3] != '\0') {
                char flag3[4] = { a[0], a[1], a[2], '\0' };
                sv_push2(&dep_mt_flags, flag3, a + 3);
            }
            else if (strcmp(a, "-nostdinc") == 0) { nostdinc = true; }
            else if (strcmp(a, "-nobuiltininc") == 0) { nobuiltininc = true; }
            else if (strcmp(a, "-o") == 0 && i + 1 < args.len) { out_file = args.items[++i]; }
            else if (has_prefix(a, "-o") && a[2] != '\0') { out_file = a + 2; }
            else if (strcmp(a, "--outdir") == 0 && i + 1 < args.len) { out_dir = args.items[++i]; }
            else if (has_prefix(a, "--outdir=")) { out_dir = a + 9; }
            else if (strcmp(a, "--emit-archive") == 0 && i + 1 < args.len) { emit_archive = args.items[++i]; }
            else if (has_prefix(a, "--emit-archive=")) { emit_archive = a + 15; }
            else if (strcmp(a, "--client") == 0) { force_client = true; }
            else if (strcmp(a, "--daemon-sock") == 0 && i + 1 < args.len) { cli_daemon_sock = args.items[++i]; }
            else if (has_prefix(a, "--daemon-sock=")) { cli_daemon_sock = a + 14; }
            else if (strcmp(a, "--batch-size") == 0 && i + 1 < args.len) {
                sv_push2(&gpucc_extra_flags, a, args.items[++i]);
            }
            else if (has_prefix(a, "--batch-size=")) {
                sv_push2(&gpucc_extra_flags, "--batch-size", a + 13);
            }
            else if (strcmp(a, "--profile") == 0 || has_prefix(a, "--arch=")) {
                sv_push(&gpucc_extra_flags, a);
            }
            else if ((strcmp(a, "-I") == 0 || strcmp(a, "-iquote") == 0) && i + 1 < args.len) {
                sv_push(&inc_quote_and_I, args.items[++i]);
            }
            else if (has_prefix(a, "-I") && a[2] != '\0') {
                sv_push(&inc_quote_and_I, a + 2);
            }
            else if (has_prefix(a, "-iquote") && a[7] != '\0') {
                sv_push(&inc_quote_and_I, a + 7);
            }
            else if (strcmp(a, "-isystem") == 0 && i + 1 < args.len) {
                sv_push(&inc_isystem, args.items[++i]);
            }
            else if (has_prefix(a, "-isystem") && a[8] != '\0') {
                sv_push(&inc_isystem, a + 8);
            }
            else if (strcmp(a, "-idirafter") == 0 && i + 1 < args.len) {
                sv_push(&inc_idirafter, args.items[++i]);
            }
            else if (has_prefix(a, "-idirafter") && a[10] != '\0') {
                sv_push(&inc_idirafter, a + 10);
            }
            else if (strcmp(a, "-D") == 0 && i + 1 < args.len) {
                const char *v = args.items[++i];
                sv_push2(&cpp_extra_flags, "-D", v);
                sv_push2(&gpucc_extra_flags, "-D", v);
            }
            else if (has_prefix(a, "-D")) {
                sv_push(&cpp_extra_flags, a);
                sv_push(&gpucc_extra_flags, a);
            }
            else if (strcmp(a, "-U") == 0 && i + 1 < args.len) {
                sv_push2(&cpp_extra_flags, "-U", args.items[++i]);
            }
            else if (has_prefix(a, "-U")) {
                sv_push(&cpp_extra_flags, a);
            }
            else if ((strcmp(a, "-include") == 0 || strcmp(a, "-imacros") == 0) && i + 1 < args.len) {
                const char *v = args.items[++i];
                sv_push2(&cpp_extra_flags, a, v);
                sv_push2(&gpucc_extra_flags, a, v);
            }
            else if (strcmp(a, "-x") == 0 && i + 1 < args.len) {
                cur_lang = args.items[++i];
                if (strcmp(cur_lang, "none") == 0) cur_lang = NULL;
            }
            else if (has_prefix(a, "-x") && a[2] != '\0') {
                cur_lang = a + 2;
                if (strcmp(cur_lang, "none") == 0) cur_lang = NULL;
            }
            else if (has_prefix(a, "-std=")) {
                user_has_std = true;
                sv_push(&cpp_extra_flags, a);
                sv_push(&gpucc_extra_flags, a);
            }
            else if (strcmp(a, "-ansi") == 0) {
                user_has_std = true;
                sv_push(&cpp_extra_flags, a);
            }
            else if (strcmp(a, "-mcmodel=kernel") == 0 ||
                     strcmp(a, "-fno-PIE") == 0 || strcmp(a, "-fno-pie") == 0 ||
                     strcmp(a, "-mno-sse") == 0 || strcmp(a, "-mno-sse2") == 0) {
                sv_push(&cpp_extra_flags, a);
                sv_push(&gpucc_extra_flags, a);
                if (strcmp(a, "-fno-PIE") == 0 || strcmp(a, "-fno-pie") == 0) {
                    sv_push(&link_all_flags, a);
                }
            }
            else if (is_c_dialect_flag(a)) {
                sv_push(&cpp_extra_flags, a);
                if (strcmp(a, "-funsigned-char") == 0 || strcmp(a, "-fsigned-char") == 0) {
                    sv_push(&gpucc_extra_flags, a);
                }
                if (strcmp(a, "-pthread") == 0) {
                    sv_push(&link_all_flags, a);
                }
            }
            else if ((strcmp(a, "-l") == 0 || strcmp(a, "-L") == 0) && i + 1 < args.len) {
                sv_push2(&link_all_flags, a, args.items[++i]);
            }
            else if (strcmp(a, "-B") == 0 && i + 1 < args.len) {
                const char *v = args.items[++i];
                sv_push2(&link_all_flags, "-B", v);
            }
            else if (has_prefix(a, "-B")) {
                sv_push(&link_all_flags, a);
            }
            else if (has_prefix(a, "-l") || has_prefix(a, "-L") || has_prefix(a, "-Wl,") ||
                     strcmp(a, "-static") == 0 || strcmp(a, "-shared") == 0 ||
                     strcmp(a, "-rdynamic") == 0 || strcmp(a, "-pie") == 0 ||
                     strcmp(a, "-no-pie") == 0 || strcmp(a, "-nostdlib") == 0 ||
                     strcmp(a, "-nodefaultlibs") == 0 || strcmp(a, "-nostartfiles") == 0 ||
                     strcmp(a, "-s") == 0) {
                sv_push(&link_all_flags, a);
            }
            else if (strcmp(a, "-Xlinker") == 0 && i + 1 < args.len) {
                sv_push2(&link_all_flags, "-Xlinker", args.items[++i]);
            }
            else if (is_two_arg_ignored_flag(a) && i + 1 < args.len) {
                i++;
            }
            continue;
        }

        // Positional file argument (including "-")
        if (cur_lang) {
            if (strcmp(cur_lang, "c") == 0 || strcmp(cur_lang, "cpp-output") == 0 ||
                strcmp(cur_lang, "c-header") == 0) {
                sv_push(&c_inputs, a);
            } else if (strcmp(cur_lang, "assembler") == 0 ||
                       strcmp(cur_lang, "assembler-with-cpp") == 0) {
                sv_push(&asm_inputs, a);
            } else if (has_prefix(cur_lang, "c++")) {
                sv_push(&cxx_inputs, a);
            } else {
                sv_push(&c_inputs, a);
            }
        } else if (strcmp(a, "-") == 0) {
            sv_push(&c_inputs, a);
        } else if (has_suffix(a, ".c") || has_suffix(a, ".i")) {
            sv_push(&c_inputs, a);
        } else if (has_suffix(a, ".s") || has_suffix(a, ".S") || has_suffix(a, ".sx")) {
            sv_push(&asm_inputs, a);
        } else if (has_suffix(a, ".cc") || has_suffix(a, ".cpp") ||
                   has_suffix(a, ".cxx") || has_suffix(a, ".C") || has_suffix(a, ".ii")) {
            sv_push(&cxx_inputs, a);
        } else {
            sv_push(&link_inputs, a);
        }
    }

    size_t compile_inputs = c_inputs.len + asm_inputs.len + cxx_inputs.len;
    size_t total_inputs = compile_inputs + link_inputs.len;

    if (flag_help && total_inputs == 0) {
        printf("Usage: gpucc-cc [GCC/Clang options] file...\n");
        printf("GCC-compatible Nix stdenv C compiler driver for gpucc (target: %s).\n\n", TARGET_TRIPLE);
        printf("Environment variables:\n");
        printf("  GPUCC_SOCKET       Unix socket path for resident gpucc daemon (auto-routes via gpucc-client)\n");
        printf("  GPUCC_BIN          Override gpucc binary path (default: %s)\n", gpucc_bin);
        printf("  GPUCC_CLIENT_BIN   Override gpucc-client binary path (default: %s)\n", gpucc_client_bin);
        printf("  GPUCC_TARGET_CC    Override x86_64 linker / preprocessor (default: %s)\n", target_cc);
        printf("  GPUCC_CPU_FALLBACK Set to 1 to fall back to GPUCC_TARGET_CC when no GPU device is present\n");
        return 0;
    }

    if (flag_v && total_inputs == 0) {
        fprintf(stderr, "Using built-in specs.\n");
        fprintf(stderr, "COLLECT_GCC=gpucc-cc\n");
        fprintf(stderr, "Target: %s\n", TARGET_TRIPLE);
        fprintf(stderr, "Configured with: --target=%s --enable-languages=c --with-gpu-backend=cuda\n", TARGET_TRIPLE);
        fprintf(stderr, "Thread model: posix\n");
        fprintf(stderr, "gcc version %s (gpucc 0.1.0)\n", COMPAT_GCC_VERSION);
        return 0;
    }

    if (total_inputs == 0) {
        fprintf(stderr, "gpucc-cc: fatal error: no input files\ncompilation terminated.\n");
        return 1;
    }

    // GCC rule: -M / -MM (without -MD / -MMD) implies preprocessor-only (-E), even if -c or -S was also passed!
    bool standalone_dep_only = ((mode_M || mode_MM) && !mode_MD && !mode_MMD);

    // GCC rule: reject -o with -c, -S, or -E when multiple compilation inputs are given
    if (!standalone_dep_only && (mode_c || mode_S || mode_E) &&
        out_file && out_file[0] && !out_dir && !emit_archive && compile_inputs > 1) {
        fprintf(stderr, "gpucc-cc: fatal error: cannot specify '-o' with '-c', '-S' or '-E' with multiple files\ncompilation terminated.\n");
        return 1;
    }

    if (cxx_inputs.len > 0) {
        const char *cxx_fb = getenv("GPUCC_CXX_FALLBACK");
        if (cxx_fb && cxx_fb[0] == '1') {
            StrVec cmd;
            sv_init(&cmd);
            sv_push(&cmd, target_cc);
            append_gcc_filtered_args(&args, &cmd);
            sv_push(&cmd, "-lstdc++");
            return run_subproc(cmd.items);
        }
        fprintf(stderr,
                "gpucc-cc: error: C++ translation unit '%s' is not supported by gpucc v1 (C99/GNU-C only).\n",
                cxx_inputs.items[0]);
        return 1;
    }

    // Build canonical include directory list in standard C lookup order:
    // 1. -iquote / -I
    // 2. -isystem
    // 3. gpucc builtin freestanding headers ($gpucc/include) — omitted when -nostdinc or -nobuiltininc
    // 4. -idirafter (Nix wrapCCWith libc-cflags) + fallback target glibc/linux-headers
    StrVec ordered_cpp_incs;
    sv_init(&ordered_cpp_incs);
    for (size_t i = 0; i < inc_quote_and_I.len; i++) {
        sv_push2(&ordered_cpp_incs, "-I", inc_quote_and_I.items[i]);
    }
    for (size_t i = 0; i < inc_isystem.len; i++) {
        sv_push2(&ordered_cpp_incs, "-isystem", inc_isystem.items[i]);
    }
    if (!nostdinc && !nobuiltininc && is_dir(DEFAULT_GPUCC_INC_DIR)) {
        sv_push2(&ordered_cpp_incs, "-isystem", DEFAULT_GPUCC_INC_DIR);
    }
    if (!nostdinc) {
        for (size_t i = 0; i < inc_idirafter.len; i++) {
            sv_push2(&ordered_cpp_incs, "-idirafter", inc_idirafter.items[i]);
        }
        if (is_dir(DEFAULT_LIBC_INC_DIR) && !sv_contains(&inc_idirafter, DEFAULT_LIBC_INC_DIR)) {
            sv_push2(&ordered_cpp_incs, "-idirafter", DEFAULT_LIBC_INC_DIR);
        }
        if (is_dir(DEFAULT_LINUX_INC_DIR) && !sv_contains(&inc_idirafter, DEFAULT_LINUX_INC_DIR)) {
            sv_push2(&ordered_cpp_incs, "-idirafter", DEFAULT_LINUX_INC_DIR);
        }
    }

    // Standalone dependency-only mode (-M / -MM without -MD / -MMD), -E preprocessor-only, or -S assembly output
    if (standalone_dep_only || mode_E || mode_S) {
        StrVec cmd;
        sv_init(&cmd);
        sv_push(&cmd, mode_S ? target_cc : target_raw_cc);
        sv_push(&cmd, "-nostdinc");
        sv_push(&cmd, "-Wno-builtin-macro-redefined");
        sv_push(&cmd, "-D__GPUCC__=1");
        push_c11_compat_flags(&cmd, &cpp_extra_flags, user_has_std);
        for (size_t k = 0; k < ordered_cpp_incs.len; k++) sv_push(&cmd, ordered_cpp_incs.items[k]);

        if (standalone_dep_only) {
            // Strip -c / -S so GCC treats -M/-MM purely as preprocessor dependency output
            bool after_dd = false;
            for (size_t i = 0; i < args.len; i++) {
                const char *a = args.items[i];
                if (!after_dd && strcmp(a, "--") == 0) { after_dd = true; sv_push(&cmd, a); continue; }
                if (!after_dd) {
                    if (is_gpucc_zero_arg_flag(a) || strcmp(a, "-c") == 0 || strcmp(a, "-S") == 0) continue;
                    if (is_gpucc_two_arg_flag(a)) { if (i + 1 < args.len) i++; continue; }
                }
                sv_push(&cmd, a);
            }
        } else {
            append_gcc_filtered_args(&args, &cmd);
        }
        return run_subproc(cmd.items);
    }

    // Link-only or pure assembler (.s/.S) invocation (zero .c inputs -> zero GPU launch needed)
    if (c_inputs.len == 0) {
        StrVec cmd;
        sv_init(&cmd);
        sv_push(&cmd, target_cc);
        append_gcc_filtered_args(&args, &cmd);
        return run_subproc(cmd.items);
    }

    // Determine daemon socket routing vs direct gpucc vs CPU fallback (BEFORE spooling stdin!)
    const char *sock = cli_daemon_sock;
    if (!sock || !sock[0]) sock = getenv("GPUCC_SOCKET");
    if (!sock || !sock[0]) sock = getenv("GPUCC_DAEMON_SOCK");

    bool use_daemon_client = false;
    if (force_client) {
        if (sock && sock[0]) setenv("GPUCC_DAEMON_SOCK", sock, 1);
        use_daemon_client = true;
    } else if (probe_unix_socket(sock)) {
        setenv("GPUCC_DAEMON_SOCK", sock, 1);
        use_daemon_client = true;
    }

    bool do_dep_gen = (mode_MD || mode_MMD);

    if (!use_daemon_client && !has_nvidia_device()) {
        const char *cpu_fb = getenv("GPUCC_CPU_FALLBACK");
        if (cpu_fb && cpu_fb[0] == '1') {
            fprintf(stderr, "gpucc-cc: notice: no /dev/nvidia* device visible; GPUCC_CPU_FALLBACK=1 delegating to %s\n",
                    target_cc);
            if (out_dir || emit_archive || (mode_c && c_inputs.len > 1)) {
                char *fb_dir = NULL;
                if (emit_archive) {
                    char *dt = xasprintf("%s/gpucc_fb_ar_XXXXXX", get_tmpdir());
                    if (!mkdtemp(dt)) { perror("gpucc-cc: mkdtemp"); free(dt); return 1; }
                    register_temp_dir(dt);
                    fb_dir = dt;
                } else if (out_dir) {
                    if (!mkdir_p(out_dir)) {
                        fprintf(stderr, "gpucc-cc: failed to create --outdir '%s'\n", out_dir);
                        return 1;
                    }
                    fb_dir = xstrdup(out_dir);
                } else {
                    fb_dir = xstrdup(".");
                }

                bool shared_mf = (do_dep_gen && dep_mf && c_inputs.len > 1);
                StrVec tmp_mf_list;
                sv_init(&tmp_mf_list);
                StrVec ar_objs;
                sv_init(&ar_objs);

                for (size_t idx = 0; idx < c_inputs.len; idx++) {
                    char *opath = NULL;
                    if (!out_dir && !emit_archive) {
                        char *st = stem_of(c_inputs.items[idx]);
                        opath = xasprintf("%s.o", st);
                        free(st);
                    } else {
                        char *orel = obj_rel_name_for(&c_inputs, idx);
                        size_t dl = strlen(fb_dir);
                        opath = (fb_dir[dl - 1] == '/') ? xasprintf("%s%s", fb_dir, orel) : xasprintf("%s/%s", fb_dir, orel);
                        free(orel);
                    }
                    if (emit_archive) register_temp_file(opath);

                    StrVec fcmd;
                    sv_init(&fcmd);
                    sv_push(&fcmd, target_cc);
                    sv_push(&fcmd, "-c");
                    sv_push(&fcmd, "-nostdinc");
                    sv_push(&fcmd, "-Wno-builtin-macro-redefined");
                    sv_push(&fcmd, "-D__GPUCC__=1");
                    push_c11_compat_flags(&fcmd, &cpp_extra_flags, user_has_std);
                    if (do_dep_gen) {
                        sv_push(&fcmd, mode_MMD ? "-MMD" : "-MD");
                        if (mode_MP) sv_push(&fcmd, "-MP");
                        char *mf_use = NULL;
                        if (shared_mf) {
                            mf_use = xasprintf("%s/gpucc_dep_XXXXXX.d", get_tmpdir());
                            int dfd = mkstemps(mf_use, 2);
                            if (dfd < 0) { perror("gpucc-cc: mkstemps"); return 1; }
                            close(dfd);
                            register_temp_file(mf_use);
                            sv_push(&tmp_mf_list, mf_use);
                        } else if (dep_mf) {
                            mf_use = xstrdup(dep_mf);
                        } else {
                            mf_use = default_dep_path(out_file, out_dir, &c_inputs, idx);
                        }
                        sv_push2(&fcmd, "-MF", mf_use);
                        free(mf_use);
                        if (dep_mt_flags.len > 0) {
                            for (size_t k = 0; k < dep_mt_flags.len; k++) sv_push(&fcmd, dep_mt_flags.items[k]);
                        } else {
                            char *tgt = default_dep_target(out_file, out_dir, &c_inputs, idx, true);
                            sv_push2(&fcmd, "-MQ", tgt);
                            free(tgt);
                        }
                    }
                    for (size_t k = 0; k < ordered_cpp_incs.len; k++) sv_push(&fcmd, ordered_cpp_incs.items[k]);
                    for (size_t k = 0; k < cpp_extra_flags.len; k++) sv_push(&fcmd, cpp_extra_flags.items[k]);
                    sv_push(&fcmd, c_inputs.items[idx]);
                    sv_push2(&fcmd, "-o", opath);
                    int frc = run_subproc(fcmd.items);
                    if (frc != 0) return frc;
                    sv_push_owned(&ar_objs, opath);
                }

                if (shared_mf) {
                    FILE *out_fp = fopen(dep_mf, "wb");
                    if (!out_fp) { perror("gpucc-cc: fopen depfile"); return 1; }
                    char cbuf[8192];
                    for (size_t k = 0; k < tmp_mf_list.len; k++) {
                        FILE *in_fp = fopen(tmp_mf_list.items[k], "rb");
                        if (in_fp) {
                            size_t nr;
                            while ((nr = fread(cbuf, 1, sizeof(cbuf), in_fp)) > 0) fwrite(cbuf, 1, nr, out_fp);
                            fclose(in_fp);
                        }
                    }
                    fclose(out_fp);
                }

                if (emit_archive) {
                    unlink(emit_archive);
                    StrVec arcmd;
                    sv_init(&arcmd);
                    sv_push(&arcmd, target_ar);
                    sv_push(&arcmd, "crs");
                    sv_push(&arcmd, emit_archive);
                    for (size_t k = 0; k < ar_objs.len; k++) sv_push(&arcmd, ar_objs.items[k]);
                    return run_subproc(arcmd.items);
                }
                free(fb_dir);
                return 0;
            }

            StrVec fb_cmd;
            sv_init(&fb_cmd);
            sv_push(&fb_cmd, target_cc);
            push_c11_compat_flags(&fb_cmd, &cpp_extra_flags, user_has_std);
            if (!nostdinc && !nobuiltininc && is_dir(DEFAULT_GPUCC_INC_DIR)) {
                sv_push2(&fb_cmd, "-isystem", DEFAULT_GPUCC_INC_DIR);
            }
            append_gcc_filtered_args(&args, &fb_cmd);
            return run_subproc(fb_cmd.items);
        }
        fprintf(stderr,
                "gpucc-cc: error: no NVIDIA GPU device (/dev/nvidia0 or /dev/nvidiactl) visible in environment.\n"
                "  - For Nix sandboxed builds, add to nix.conf:\n"
                "      extra-sandbox-paths = /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-modeset\n"
                "  - Or point GPUCC_SOCKET at a reachable host gpucc --daemon socket.\n");
        return 1;
    }

    // Spool stdin ("-") inputs to dynamic heap-allocated temporary .c files (cleaned up via atexit!)
    for (size_t i = 0; i < c_inputs.len; i++) {
        if (strcmp(c_inputs.items[i], "-") == 0) {
            char *tmpl = xasprintf("%s/gpucc_stdin_XXXXXX.c", get_tmpdir());
            int tfd = mkstemps(tmpl, 2);
            if (tfd < 0) {
                perror("gpucc-cc: mkstemps");
                free(tmpl);
                return 1;
            }
            register_temp_file(tmpl);
            char buf[8192];
            ssize_t nr;
            while ((nr = read(STDIN_FILENO, buf, sizeof(buf))) > 0) {
                ssize_t off = 0;
                while (off < nr) {
                    ssize_t nw = write(tfd, buf + off, (size_t)(nr - off));
                    if (nw <= 0) { close(tfd); return 1; }
                    off += nw;
                }
            }
            close(tfd);
            c_inputs.items[i] = tmpl;
        }
    }

    const char *compiler_exe = use_daemon_client ? gpucc_client_bin : gpucc_bin;

    // Decide whether we are doing compile-only (-c / --outdir / --emit-archive) or compile+link
    bool do_link = !mode_c && !out_dir && !emit_archive;
    char *link_tmpdir = NULL;
    if (do_link) {
        link_tmpdir = xasprintf("%s/gpucc_cc_objs_XXXXXX", get_tmpdir());
        if (!mkdtemp(link_tmpdir)) {
            perror("gpucc-cc: mkdtemp");
            free(link_tmpdir);
            return 1;
        }
        register_temp_dir(link_tmpdir);
    }

    // Assemble any .s / .S inputs alongside .c inputs
    StrVec extra_objs;
    sv_init(&extra_objs);
    for (size_t i = 0; i < asm_inputs.len; i++) {
        char *asm_obj = NULL;
        if (!do_link && out_file && c_inputs.len == 0 && asm_inputs.len == 1) {
            asm_obj = xstrdup(out_file);
        } else if (do_link) {
            asm_obj = xasprintf("%s/asm_%zu.o", link_tmpdir, i);
            register_temp_file(asm_obj);
        } else if (out_dir) {
            if (!mkdir_p(out_dir)) return 1;
            char *st = stem_of(asm_inputs.items[i]);
            size_t dl = strlen(out_dir);
            asm_obj = (out_dir[dl - 1] == '/') ? xasprintf("%s%s.o", out_dir, st) : xasprintf("%s/%s.o", out_dir, st);
            free(st);
        } else {
            char *st = stem_of(asm_inputs.items[i]);
            asm_obj = xasprintf("%s.o", st);
            free(st);
        }
        StrVec acmd;
        sv_init(&acmd);
        sv_push(&acmd, target_cc);
        sv_push(&acmd, "-c");
        for (size_t k = 0; k < ordered_cpp_incs.len; k++) sv_push(&acmd, ordered_cpp_incs.items[k]);
        for (size_t k = 0; k < cpp_extra_flags.len; k++) sv_push(&acmd, cpp_extra_flags.items[k]);
        sv_push(&acmd, asm_inputs.items[i]);
        sv_push2(&acmd, "-o", asm_obj);
        int arc = run_subproc(acmd.items);
        if (arc != 0) return arc;
        sv_push_owned(&extra_objs, asm_obj);
    }

    // Build GPU compilation command (gpucc or gpucc-client)
    StrVec gcmd;
    sv_init(&gcmd);
    sv_push(&gcmd, compiler_exe);
    sv_push(&gcmd, "-c");
    sv_push(&gcmd, "-nostdinc");

    if (do_link) {
        sv_push2(&gcmd, "--outdir", link_tmpdir);
        // Register expected temporary link object paths for automatic cleanup
        for (size_t i = 0; i < c_inputs.len; i++) {
            char *orel = obj_rel_name_for(&c_inputs, i);
            char *opath = xasprintf("%s/%s", link_tmpdir, orel);
            register_temp_file(opath);
            free(opath);
            free(orel);
        }
    } else {
        if (out_dir) sv_push2(&gcmd, "--outdir", out_dir);
        if (emit_archive) sv_push2(&gcmd, "--emit-archive", emit_archive);
        if (out_file) sv_push2(&gcmd, "-o", out_file);
    }

    for (size_t i = 0; i < inc_quote_and_I.len; i++) {
        sv_push2(&gcmd, "-I", inc_quote_and_I.items[i]);
    }
    for (size_t i = 0; i < inc_isystem.len; i++) {
        sv_push2(&gcmd, "-isystem", inc_isystem.items[i]);
    }
    if (!nostdinc && !nobuiltininc && is_dir(DEFAULT_GPUCC_INC_DIR)) {
        sv_push2(&gcmd, "-isystem", DEFAULT_GPUCC_INC_DIR);
    }
    if (!nostdinc) {
        for (size_t i = 0; i < inc_idirafter.len; i++) {
            sv_push2(&gcmd, "-idirafter", inc_idirafter.items[i]);
        }
        if (is_dir(DEFAULT_LIBC_INC_DIR) && !sv_contains(&inc_idirafter, DEFAULT_LIBC_INC_DIR)) {
            sv_push2(&gcmd, "-idirafter", DEFAULT_LIBC_INC_DIR);
        }
        if (is_dir(DEFAULT_LINUX_INC_DIR) && !sv_contains(&inc_idirafter, DEFAULT_LINUX_INC_DIR)) {
            sv_push2(&gcmd, "-idirafter", DEFAULT_LINUX_INC_DIR);
        }
    }

    bool defines_gnuc = false, defines_ulp = false;
    for (size_t i = 0; i < gpucc_extra_flags.len; i++) {
        const char *f = gpucc_extra_flags.items[i];
        if (has_prefix(f, "-D__GNUC__") || strcmp(f, "__GNUC__") == 0 || has_prefix(f, "__GNUC__=")) defines_gnuc = true;
        if (strstr(f, "__USER_LABEL_PREFIX__") != NULL) defines_ulp = true;
    }
    if (defines_gnuc && !defines_ulp) {
        sv_push(&gcmd, "-D__USER_LABEL_PREFIX__=");
    }
    for (size_t i = 0; i < gpucc_extra_flags.len; i++) {
        sv_push(&gcmd, gpucc_extra_flags.items[i]);
    }
    for (size_t i = 0; i < c_inputs.len; i++) {
        sv_push(&gcmd, c_inputs.items[i]);
    }

    if (flag_v) {
        fprintf(stderr, "gpucc-cc: exec:");
        for (size_t i = 0; i < gcmd.len; i++) fprintf(stderr, " %s", gcmd.items[i]);
        fprintf(stderr, "\n");
    }

    // Launch GPU compilation FIRST so GPU/daemon executes CONCURRENTLY with unwrapped target_raw_cc syntax/dep check!
    pid_t gpucc_pid = spawn_subproc(gcmd.items);
    if (gpucc_pid < 0) return 1;

    const char *skip_chk_env = getenv("GPUCC_SKIP_SYNTAX_CHECK");
    bool do_syntax_check = !(skip_chk_env && skip_chk_env[0] == '1');
    int syntax_rc = 0;

    if (do_syntax_check && !do_dep_gen) {
        // Note: GCC's driver spawns `cc1` serially per input file! Shard c_inputs across up to 16
        // parallel unwrapped target_raw_cc workers concurrently with GPU execution (~10x faster on batches!).
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        size_t nworkers = (ncpu > 1) ? (size_t)ncpu : 4;
        if (nworkers > 16) nworkers = 16;
        if (nworkers > c_inputs.len) nworkers = c_inputs.len;

        pid_t wpids[16];
        size_t spawned = 0;
        for (size_t w = 0; w < nworkers; w++) {
            size_t s_beg = (w * c_inputs.len) / nworkers;
            size_t s_end = ((w + 1) * c_inputs.len) / nworkers;
            if (s_beg >= s_end) continue;

            StrVec scmd;
            sv_init(&scmd);
            sv_push(&scmd, target_raw_cc);
            sv_push(&scmd, "-fsyntax-only");
            sv_push(&scmd, "-nostdinc");
            sv_push(&scmd, "-Wno-builtin-macro-redefined");
            sv_push(&scmd, "-D__GPUCC__=1");
            push_c11_compat_flags(&scmd, &cpp_extra_flags, user_has_std);
            for (size_t k = 0; k < ordered_cpp_incs.len; k++) sv_push(&scmd, ordered_cpp_incs.items[k]);
            for (size_t k = 0; k < cpp_extra_flags.len; k++) sv_push(&scmd, cpp_extra_flags.items[k]);
            for (size_t k = s_beg; k < s_end; k++) sv_push(&scmd, c_inputs.items[k]);

            pid_t sp = spawn_subproc(scmd.items);
            if (sp < 0) { syntax_rc = 1; break; }
            wpids[spawned++] = sp;
        }
        for (size_t w = 0; w < spawned; w++) {
            int wrc = wait_subproc(wpids[w]);
            if (wrc != 0 && syntax_rc == 0) syntax_rc = wrc;
        }
    } else if (do_dep_gen) {
        // Parallelized unwrapped target_raw_cc depfile (+ optional -fsyntax-only) generation
        if (out_dir && !dep_mf && !mkdir_p(out_dir)) {
            syntax_rc = 1;
        } else {
            bool sys_free = mode_MMD;
            bool shared_mf = (dep_mf != NULL && c_inputs.len > 1);
            StrVec tmp_mf_list;
            sv_init(&tmp_mf_list);

            const size_t max_jobs = 16;
            pid_t active_pids[16];
            size_t active_cnt = 0;

            for (size_t idx = 0; idx < c_inputs.len && syntax_rc == 0; idx++) {
                if (active_cnt >= max_jobs) {
                    int wrc = wait_subproc(active_pids[0]);
                    if (wrc != 0) syntax_rc = wrc;
                    for (size_t s = 1; s < active_cnt; s++) active_pids[s - 1] = active_pids[s];
                    active_cnt--;
                    if (syntax_rc != 0) break;
                }

                char *mf_use = NULL;
                if (shared_mf) {
                    mf_use = xasprintf("%s/gpucc_dep_XXXXXX.d", get_tmpdir());
                    int dfd = mkstemps(mf_use, 2);
                    if (dfd < 0) { perror("gpucc-cc: mkstemps"); syntax_rc = 1; free(mf_use); break; }
                    close(dfd);
                    register_temp_file(mf_use);
                    sv_push(&tmp_mf_list, mf_use);
                } else if (dep_mf) {
                    mf_use = xstrdup(dep_mf);
                } else {
                    mf_use = default_dep_path(out_file, out_dir, &c_inputs, idx);
                }

                StrVec dcmd;
                sv_init(&dcmd);
                sv_push(&dcmd, target_raw_cc);
                if (do_syntax_check) {
                    sv_push(&dcmd, "-fsyntax-only");
                    sv_push(&dcmd, sys_free ? "-MMD" : "-MD");
                } else {
                    sv_push(&dcmd, sys_free ? "-MM" : "-M");
                }
                sv_push(&dcmd, "-nostdinc");
                sv_push(&dcmd, "-Wno-builtin-macro-redefined");
                sv_push(&dcmd, "-D__GPUCC__=1");
                push_c11_compat_flags(&dcmd, &cpp_extra_flags, user_has_std);
                if (mode_MP) sv_push(&dcmd, "-MP");
                sv_push2(&dcmd, "-MF", mf_use);
                free(mf_use);

                if (dep_mt_flags.len > 0) {
                    for (size_t k = 0; k < dep_mt_flags.len; k++) sv_push(&dcmd, dep_mt_flags.items[k]);
                } else {
                    char *tgt = default_dep_target(out_file, out_dir, &c_inputs, idx, mode_c);
                    // Pass -MQ (not -MT) so spaces and '$' in output paths are properly Make-escaped
                    sv_push2(&dcmd, "-MQ", tgt);
                    free(tgt);
                }
                for (size_t k = 0; k < ordered_cpp_incs.len; k++) sv_push(&dcmd, ordered_cpp_incs.items[k]);
                for (size_t k = 0; k < cpp_extra_flags.len; k++) sv_push(&dcmd, cpp_extra_flags.items[k]);
                sv_push(&dcmd, c_inputs.items[idx]);

                pid_t dpid = spawn_subproc(dcmd.items);
                if (dpid < 0) { syntax_rc = 1; break; }
                active_pids[active_cnt++] = dpid;
            }
            for (size_t s = 0; s < active_cnt; s++) {
                int wrc = wait_subproc(active_pids[s]);
                if (wrc != 0 && syntax_rc == 0) syntax_rc = wrc;
            }

            if (syntax_rc == 0 && shared_mf) {
                FILE *out_fp = fopen(dep_mf, "wb");
                if (!out_fp) {
                    perror("gpucc-cc: fopen depfile");
                    syntax_rc = 1;
                } else {
                    char cbuf[8192];
                    for (size_t k = 0; k < tmp_mf_list.len; k++) {
                        FILE *in_fp = fopen(tmp_mf_list.items[k], "rb");
                        if (in_fp) {
                            size_t nr;
                            while ((nr = fread(cbuf, 1, sizeof(cbuf), in_fp)) > 0) fwrite(cbuf, 1, nr, out_fp);
                            fclose(in_fp);
                        }
                    }
                    fclose(out_fp);
                }
            }
        }
    }

    int grc = wait_subproc(gpucc_pid);

    if (syntax_rc != 0 || grc != 0) {
        unlink_gpucc_outputs_on_failure(do_link, link_tmpdir, out_file, out_dir, emit_archive, &c_inputs);
        return (syntax_rc != 0) ? syntax_rc : grc;
    }

    if (!do_link) {
        if (emit_archive && emit_archive[0]) {
            const char *ranlib_bin = getenv("GPUCC_RANLIB");
            if (!ranlib_bin || !ranlib_bin[0]) ranlib_bin = DEFAULT_TARGET_RANLIB;
            char *rargv[] = { (char *)ranlib_bin, (char *)emit_archive, NULL };
            int rrc = run_subproc(rargv);
            if (rrc != 0) return rrc;
        }
        if (mode_c && out_file && out_file[0] && c_inputs.len == 1) {
            struct stat ost;
            if (stat(out_file, &ost) != 0 || ost.st_size < 64) {
                fprintf(stderr, "gpucc-cc: error: gpucc failed to emit valid ELF object '%s'\n", out_file);
                unlink(out_file);
                return 1;
            }
        }
        return 0;
    }

    // Link GPU-compiled EM_X86_64 objects with target_cc (preserving all Nix cc-wrapper LDFLAGS!)
    StrVec lcmd;
    sv_init(&lcmd);
    sv_push(&lcmd, target_cc);

    for (size_t i = 0; i < c_inputs.len; i++) {
        char *orel = obj_rel_name_for(&c_inputs, i);
        char *opath = xasprintf("%s/%s", link_tmpdir, orel);
        sv_push_owned(&lcmd, opath);
        free(orel);
    }
    for (size_t i = 0; i < extra_objs.len; i++) sv_push(&lcmd, extra_objs.items[i]);
    for (size_t i = 0; i < link_inputs.len; i++) sv_push(&lcmd, link_inputs.items[i]);
    for (size_t i = 0; i < link_all_flags.len; i++) sv_push(&lcmd, link_all_flags.items[i]);
    sv_push2(&lcmd, "-o", (out_file && out_file[0]) ? out_file : "a.out");

    return run_subproc(lcmd.items);
}
