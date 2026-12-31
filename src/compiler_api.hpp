#pragma once
#include "common.cuh"
#include <vector>
#include <string>
#include <functional>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <sys/uio.h>

// In-place zero-copy pruning of unreferenced global/weak SHN_UNDEF symbols in ELF64 ET_REL buffers (closes Issue #11).
inline void prune_elf64_unreferenced_undef_inplace(uint8_t* data, size_t len) {
    if (!data || len < 64) return;
    if (data[0] != 0x7f || data[1] != 'E' || data[2] != 'L' || data[3] != 'F' || data[4] != 2 || data[5] != 1) return;
    #pragma pack(push, 1)
    struct Ehdr {
        uint8_t e_ident[16]; uint16_t e_type, e_machine; uint32_t e_version;
        uint64_t e_entry, e_phoff, e_shoff; uint32_t e_flags;
        uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
    };
    struct Shdr {
        uint32_t sh_name, sh_type; uint64_t sh_flags, sh_addr, sh_offset, sh_size;
        uint32_t sh_link, sh_info; uint64_t sh_addralign, sh_entsize;
    };
    struct Sym {
        uint32_t st_name; uint8_t st_info, st_other; uint16_t st_shndx; uint64_t st_value, st_size;
    };
    struct Rela {
        uint64_t r_offset, r_info; int64_t r_addend;
    };
    struct Rel {
        uint64_t r_offset, r_info;
    };
    #pragma pack(pop)
    auto* eh = reinterpret_cast<Ehdr*>(data);
    if (eh->e_type != 1 || eh->e_shentsize != sizeof(Shdr) || eh->e_shoff == 0) return;
    if (eh->e_shoff + (size_t)eh->e_shnum * sizeof(Shdr) > len) return;
    auto* sh = reinterpret_cast<Shdr*>(data + eh->e_shoff);
    int symtab_idx = -1;
    for (uint32_t i = 1; i < eh->e_shnum; i++) {
        if (sh[i].sh_type == 2 /* SHT_SYMTAB */) { symtab_idx = (int)i; break; }
    }
    if (symtab_idx < 0) return;
    if (sh[symtab_idx].sh_offset + sh[symtab_idx].sh_size > len) return;
    uint32_t nsyms = (uint32_t)(sh[symtab_idx].sh_size / sizeof(Sym));
    uint32_t fg = sh[symtab_idx].sh_info;
    if (fg >= nsyms) return;
    auto* syms = reinterpret_cast<Sym*>(data + sh[symtab_idx].sh_offset);

    std::vector<uint8_t> ref(nsyms, 0);
    for (uint32_t s = 1; s < eh->e_shnum; s++) {
        if (sh[s].sh_link != (uint32_t)symtab_idx) continue;
        if (sh[s].sh_offset + sh[s].sh_size > len) continue;
        if (sh[s].sh_type == 4 /* SHT_RELA */) {
            auto* rl = reinterpret_cast<const Rela*>(data + sh[s].sh_offset);
            uint32_t nr = (uint32_t)(sh[s].sh_size / sizeof(Rela));
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t si = (uint32_t)(rl[r].r_info >> 32);
                if (si < nsyms) ref[si] = 1;
            }
        } else if (sh[s].sh_type == 9 /* SHT_REL */) {
            auto* rl = reinterpret_cast<const Rel*>(data + sh[s].sh_offset);
            uint32_t nr = (uint32_t)(sh[s].sh_size / sizeof(Rel));
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t si = (uint32_t)(rl[r].r_info >> 32);
                if (si < nsyms) ref[si] = 1;
            }
        } else if (sh[s].sh_type == 17 /* SHT_GROUP */ && sh[s].sh_info < nsyms) {
            ref[sh[s].sh_info] = 1;
        }
    }

    uint32_t drop = 0;
    for (uint32_t i = fg; i < nsyms; i++) {
        if (syms[i].st_shndx == 0 /* SHN_UNDEF */ && !ref[i]) drop++;
    }
    if (drop == 0) return;

    std::vector<uint32_t> remap(nsyms, 0);
    for (uint32_t i = 0; i < fg; i++) remap[i] = i;
    uint32_t dst = fg;
    for (uint32_t i = fg; i < nsyms; i++) {
        if (syms[i].st_shndx == 0 && !ref[i]) continue;
        if (dst != i) syms[dst] = syms[i];
        remap[i] = dst++;
    }
    memset(syms + dst, 0, (nsyms - dst) * sizeof(Sym));
    sh[symtab_idx].sh_size = (uint64_t)dst * sizeof(Sym);

    for (uint32_t s = 1; s < eh->e_shnum; s++) {
        if (sh[s].sh_link != (uint32_t)symtab_idx) continue;
        if (sh[s].sh_offset + sh[s].sh_size > len) continue;
        if (sh[s].sh_type == 4 /* SHT_RELA */) {
            auto* rl = reinterpret_cast<Rela*>(data + sh[s].sh_offset);
            uint32_t nr = (uint32_t)(sh[s].sh_size / sizeof(Rela));
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t si = (uint32_t)(rl[r].r_info >> 32);
                uint32_t rt = (uint32_t)(rl[r].r_info & 0xFFFFFFFFULL);
                if (si < nsyms) rl[r].r_info = ((uint64_t)remap[si] << 32) | rt;
            }
        } else if (sh[s].sh_type == 9 /* SHT_REL */) {
            auto* rl = reinterpret_cast<Rel*>(data + sh[s].sh_offset);
            uint32_t nr = (uint32_t)(sh[s].sh_size / sizeof(Rel));
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t si = (uint32_t)(rl[r].r_info >> 32);
                uint32_t rt = (uint32_t)(rl[r].r_info & 0xFFFFFFFFULL);
                if (si < nsyms) rl[r].r_info = ((uint64_t)remap[si] << 32) | rt;
            }
        }
    }
}

// Modular compilation unit API so each GPU architecture builds independently in ~15s!

struct OutputSink {
    std::vector<std::string> paths;     // full output paths
    std::vector<std::string> rel_names; // basenames for openat() and GNU ar member names
    int dir_fd = -1;                    // >= 0 when writing into --outdir via openat()
    std::string archive_path;           // non-empty when --emit-archive <file.a> is used
};

// Fast Zero-Copy GNU `ar` archive writer via writev() (1 sequential pass, ZERO 100MB buffer copy!)
inline bool write_gnu_ar_archive(
    const std::string& path,
    const std::vector<std::string>& names,
    const std::vector<const uint8_t*>& ptrs,
    const std::vector<size_t>& sizes,
    bool append = false)
{
    int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        fprintf(stderr, "gpucc: failed to open archive %s\n", path.c_str());
        return false;
    }
    const size_t n = names.size();
    for (size_t i = 0; i < n; i++) {
        if (ptrs[i] && sizes[i] >= 64) {
            prune_elf64_unreferenced_undef_inplace(const_cast<uint8_t*>(ptrs[i]), sizes[i]);
        }
    }
    std::string ext_names;
    std::vector<size_t> ext_off(n, (size_t)-1);
    for (size_t i = 0; i < n; i++) {
        if (names[i].size() > 15) {
            ext_off[i] = ext_names.size();
            ext_names.append(names[i]);
            ext_names.append("/\n", 2);
        }
    }
    if (!ext_names.empty() && (ext_names.size() & 1)) ext_names.push_back('\n');

    // Pre-format all tiny 60-byte headers in one compact buffer (~110 KB for 1,891 files)
    std::vector<char> hdrs;
    hdrs.reserve((n + 2) * 60 + 8);
    auto push_hdr = [&](const char* nm, size_t sz) -> size_t {
        size_t off = hdrs.size();
        char hdr[96];
        snprintf(hdr, sizeof(hdr), "%-16.16s%-12d%-6d%-6d%-8o%-10llu`\n",
                 nm, 0, 0, 0, 0100644, (unsigned long long)sz);
        hdrs.insert(hdrs.end(), hdr, hdr + 60);
        return off;
    };

    size_t magic_off = 0;
    if (!append) {
        const char* mag = "!<arch>\n";
        hdrs.insert(hdrs.end(), mag, mag + 8);
    }
    size_t ext_hdr_off = (size_t)-1;
    if (!ext_names.empty()) ext_hdr_off = push_hdr("//", ext_names.size());
    std::vector<size_t> mem_hdr_off(n);
    for (size_t i = 0; i < n; i++) {
        char mname[32];
        if (ext_off[i] != (size_t)-1) snprintf(mname, sizeof(mname), "/%zu", ext_off[i]);
        else snprintf(mname, sizeof(mname), "%s/", names[i].c_str());
        mem_hdr_off[i] = push_hdr(mname, sizes[i]);
    }

    static const char nl_pad[1] = {'\n'};
    std::vector<struct iovec> iovs;
    iovs.reserve(n * 3 + 4);
    auto add_iov = [&](const void* p, size_t len) {
        if (len > 0) iovs.push_back(iovec{const_cast<void*>(p), len});
    };
    if (!append) add_iov(hdrs.data() + magic_off, 8);
    if (ext_hdr_off != (size_t)-1) {
        add_iov(hdrs.data() + ext_hdr_off, 60);
        add_iov(ext_names.data(), ext_names.size());
    }
    for (size_t i = 0; i < n; i++) {
        add_iov(hdrs.data() + mem_hdr_off[i], 60);
        add_iov(ptrs[i], sizes[i]);
        if (sizes[i] & 1) add_iov(nl_pad, 1);
    }

    size_t idx = 0;
    while (idx < iovs.size()) {
        int cnt = (int)((iovs.size() - idx > 512) ? 512 : (iovs.size() - idx));
        ssize_t w = ::writev(fd, iovs.data() + idx, cnt);
        if (w <= 0) { ::close(fd); return false; }
        size_t rem = (size_t)w;
        while (rem > 0 && idx < iovs.size()) {
            if (rem >= iovs[idx].iov_len) {
                rem -= iovs[idx].iov_len;
                idx++;
            } else {
                iovs[idx].iov_base = (uint8_t*)iovs[idx].iov_base + rem;
                iovs[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    ::close(fd);
    return true;
}

struct CompiledObjResult {
    std::vector<uint8_t> elf_buf;
    uint8_t* pinned_buf = nullptr;   // optional caller-owned cudaMallocHost buffer!
    size_t   pinned_cap = 0;
    uint32_t total_bytes = 0;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint32_t> tu_text_size;
    // Optional callbacks: start_bg_pin invoked AFTER ArchDPool cudaMallocs (zero driver-lock contention!),
    // ensure_pinned_ready invoked right before D2H to join & populate pinned_buf/pinned_cap!
    std::function<void()> start_bg_pin;
    std::function<void(uint8_t*& pinned_buf, size_t& pinned_cap)> ensure_pinned_ready;
    // Optional wave-overlapped async finalizer (runs hybrid in-process + Mini-GAS + ELF64 merge + disk/archive write!)
    std::function<bool(const OutputSink&, bool /*append_archive*/)> async_finalize_and_write;
};

struct GpuPchContext {
    uint32_t num_pchs      = 0;
    uint32_t pch_max_jobs  = 0;
    uint32_t max_pch_syms  = 0;
    TokenStreamSoA pch_ts{};
    void*    d_pch_envs    = nullptr; // TuEnv[num_pchs]
    void*    d_pch_raw_jobs = nullptr; // FuncJob[num_pchs * pch_max_jobs]
    uint32_t* d_pch_fcnt   = nullptr; // uint32_t[num_pchs]
    // Owned backing slabs freed by gpu_release_multi_pch
    void*    d_slab_types  = nullptr;
    void*    d_slab_fields = nullptr;
    void*    d_slab_params = nullptr;
    void*    d_slab_syms   = nullptr;
    void*    d_slab_shash  = nullptr;
    void*    d_slab_thash  = nullptr;
    void*    d_slab_rodata = nullptr;
    void*    d_slab_data   = nullptr;
    void*    d_slab_drelocs = nullptr;
    void*    d_slab_synth  = nullptr;
    void*    d_slab_csecs  = nullptr;
    void*    d_slab_cdata  = nullptr;
    void*    d_slab_asmtxt = nullptr;
    std::vector<char> h_pch_src;      // Host copy of pch_ts.d_src for rare FullGAS fallback
};

void gpu_arch_d_release_pool();
void gpu_frontend_release_cache();
void gpu_frontend_invalidate_pp_cache();

// frontend.cu
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id = nullptr);

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms);

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms);

// arch_c.cu (Data-Parallel Frontend + Length-Sorted Function-Parallel Direct x86-64 Codegen)
void gpu_run_backend_arch_c(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_ab.cu (Arch A: 1-TU-per-thread naive SIMT; Arch B: 1-TU-per-warp cooperative)
void gpu_run_backend_arch_a(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

void gpu_run_backend_arch_b(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_d.cu (Decoupled Multi-Kernel GPU IR Pipeline: Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lowering, Parallel ELF)
void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms);

void gpu_release_multi_pch(GpuPchContext& pch);

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags = 0,
    const GpuPchContext* pch = nullptr,
    const int8_t* d_tu_pch_id = nullptr);
