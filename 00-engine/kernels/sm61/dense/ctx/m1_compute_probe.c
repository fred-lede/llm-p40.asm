/*
 * m1_compute_probe.c — M1 gate for the nouveau/DRM driver layer (Plan A).
 *
 * Question: can the open-source nouveau driver on GPU0 (04:00.0, GP102/P40,
 * /dev/dri/renderD131) accept a compute-class (0xc0c0 PASCAL_COMPUTE_A)
 * dispatch via the VM_BIND/EXEC uAPI?
 *
 * Correct order (kernel source, v7.0):
 *   VM_INIT -> CHANNEL_ALLOC -> GEM_NEW -> VM_BIND -> EXEC
 * Both nouveau_abi16_ioctl_channel_alloc() and nouveau_gem_ioctl_new()
 * call __nouveau_cli_disable_uvmm_noinit(), which sets cli->uvmm.disabled
 * if VM_INIT has not run yet. So VM_INIT MUST be first; the prior probe
 * did CHANNEL_ALLOC first and then VM_INIT returned ENOSYS.
 *
 * VM_INIT params (Mesa/NVK): kernel_managed_addr = 1<<39,
 * kernel_managed_size = 1<<39 (kernel-managed [1<<39, 1<<40); UMD VA in
 * [0, 1<<39)). Prior probe used {0,0}.
 *
 * EXEC requires (nouveau_exec_ioctl_exec): cli_uvmm set (VM_INIT first),
 * a channel found in abi16->channels with chid == req->channel, and
 * chan->user.oclass >= NV50_CHANNEL_GPFIFO (0x506f). CHANNEL_ALLOC with
 * fb_ctxdma_handle=~0 + tt_ctxdma_handle=0x01 (GR) creates such a channel.
 *
 * Push buffer: GEM_NEW a GART|MAPPABLE BO, mmap it, fill with a method
 * stream (NVM_HDR61 header format: (3<<29)|(cnt<<16)|(subch<<13)|
 * (mthd>>2)), VM_BIND it at a UMD VA, then EXEC with push {va, va_len}.
 * The kernel's nouveau_exec_job_run() writes the GPFIFO ring entry
 * (nvif_chan506f_gpfifo_push) and releases the channel semaphore
 * (nvif_chan906f_sem_release) after pushing.
 *
 * Phase 1 (PRIMARY): SET_OBJECT subch1 -> 0xc0c0 PASCAL_COMPUTE_A + NOP.
 * Verdict = EXEC returns 0 AND no channel-kill/GR errors in journalctl -k.
 * Phase 2 (SECONDARY, only if Phase 1 clean): k_smoke via QMD + SEND_PCAS.
 *
 * Build: gcc -Wall -Wextra -O2 -o m1_compute_probe m1_compute_probe.c
 * Run:   ./m1_compute_probe [/dev/dri/renderD131]
 * GPU0 ONLY. GPU1 (aa:00.0, nvidia driver) is never opened.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <limits.h>
#include <stdint.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

#define NVM_HDR61(subc, mthd, cnt) \
    (((uint32_t)3 << 29) | ((uint32_t)(cnt) << 16) | \
     ((uint32_t)(subc) << 13) | (((uint32_t)(mthd) >> 2) & 0xfff))

#define PUSH_DWORDS 2
#define BO_LEN      4096

/* NVIF subchannel allocation (Mesa nouveau_ws_subchan_alloc): CHANNEL_ALLOC
 * alone creates no subchannels on Pascal (nr_subchan=0); FECS faults at 0x0
 * (PDE) when the pushbuffer header references subch 1 with no class. The
 * NVIF ioctl (DRM_NOUVEAU_NVIF) creates the subchannel object. */
struct nvif_ioctl_v0_hdr { uint8_t version; uint8_t type; uint8_t pad02[4];
                           uint8_t owner; uint8_t route;
                           uint64_t token; uint64_t object; };
struct nvif_new_v0 { uint8_t version; uint8_t pad01[6]; uint8_t route;
                     uint64_t token; uint64_t object;
                     uint32_t handle; int32_t oclass; uint8_t data[16]; };
struct nvif_args { struct nvif_ioctl_v0_hdr ioctl; struct nvif_new_v0 new; };
#define DRM_IOCTL_NOUVEAU_NVIF_TEST \
    DRM_IOWR(DRM_COMMAND_BASE + DRM_NOUVEAU_NVIF, struct nvif_args)
/* VAs overridable via env M1_PUSHVA/M1_OUTVA (hex) to test the low-32-bit
 * GPFIFO-entry hypothesis: 0x100000000 has lower_32=0 -> if method fetch uses
 * only low 32 bits, FECS reads 0x0. A VA < 2^32 (e.g. 0x100000) isolates it. */
#define PUSH_VA     0x100000000ULL /* UMD VA in [0, 1<<39) */
#define OUT_VA      0x100001000ULL
static uint64_t push_va = PUSH_VA, out_va = OUT_VA;

static const char *find_render_node(void)
{
    static char node[PATH_MAX];
    DIR *d = opendir("/sys/class/dri");
    struct dirent *e;
    if (!d) return NULL;
    while ((e = readdir(d))) {
        char link[PATH_MAX], target[PATH_MAX];
        if (strncmp(e->d_name, "renderD", 7) != 0) continue;
        snprintf(link, sizeof(link), "/sys/class/dri/%s/device", e->d_name);
        ssize_t n = readlink(link, target, sizeof(target) - 1);
        if (n < 0) continue;
        target[n] = '\0';
        if (strstr(target, "0000:04:00.0")) {
            snprintf(node, sizeof(node), "/dev/dri/%s", e->d_name);
            closedir(d);
            return node;
        }
    }
    closedir(d);
    return NULL;
}

static int gem_new(int fd, uint32_t size, uint32_t domain, uint32_t *handle,
                   uint64_t *map_handle)
{
    struct drm_nouveau_gem_new gn;
    memset(&gn, 0, sizeof(gn));
    gn.info.size = size;
    gn.info.domain = domain;
    gn.channel_hint = 0;
    gn.align = 0;
    int r = ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn);
    int e = errno;
    printf("[m1] GEM_NEW(size=%u domain=0x%x): ret=%d errno=%d (%s) "
           "handle=%u offset=0x%llx map_handle=0x%llx\n",
           size, domain, r, e, r < 0 ? strerror(e) : "ok",
           gn.info.handle, (unsigned long long)gn.info.offset,
           (unsigned long long)gn.info.map_handle);
    if (r < 0) return -1;
    *handle = gn.info.handle;
    *map_handle = gn.info.map_handle;
    return 0;
}

static int vm_bind_op(int fd, uint32_t handle, uint64_t addr, uint64_t range)
{
    struct drm_nouveau_vm_bind_op op;
    memset(&op, 0, sizeof(op));
    op.op = DRM_NOUVEAU_VM_BIND_OP_MAP;
    op.flags = 0;
    op.handle = handle;
    op.pad = 0;
    op.addr = addr;
    op.bo_offset = 0;
    op.range = range;
    struct drm_nouveau_vm_bind vb;
    memset(&vb, 0, sizeof(vb));
    vb.op_count = 1;
    vb.flags = 0;
    vb.wait_count = 0;
    vb.sig_count = 0;
    vb.wait_ptr = 0;
    vb.sig_ptr = 0;
    vb.op_ptr = (uint64_t)(uintptr_t)&op;
    int r = ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &vb);
    int e = errno;
    printf("[m1] VM_BIND(handle=%u addr=0x%llx range=0x%llx): ret=%d "
           "errno=%d (%s)\n", handle, (unsigned long long)addr,
           (unsigned long long)range, r, e, r < 0 ? strerror(e) : "ok");
    return r < 0 ? -1 : 0;
}

int main(int argc, char **argv)
{
    const char *node = (argc > 1) ? argv[1] : find_render_node();
    if (!node) node = "/dev/dri/renderD131";
    printf("[m1] node=%s\n", node);
    { const char *ev = getenv("M1_PUSHVA"); if (ev) push_va = strtoull(ev, NULL, 0); }
    { const char *ev = getenv("M1_OUTVA"); if (ev) out_va = strtoull(ev, NULL, 0); }
    printf("[m1] push_va=0x%llx out_va=0x%llx\n",
           (unsigned long long)push_va, (unsigned long long)out_va);

    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "[m1] open %s: %s\n", node, strerror(errno));
        return 1;
    }

    /* 1. VM_INIT FIRST (before CHANNEL_ALLOC / GEM_NEW). */
    struct drm_nouveau_vm_init vm;
    memset(&vm, 0, sizeof(vm));
    vm.kernel_managed_addr = 1ULL << 39;
    vm.kernel_managed_size = 1ULL << 39;
    int r = ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &vm);
    int e = errno;
    printf("[m1] VM_INIT(addr=0x%llx size=0x%llx): ret=%d errno=%d (%s)\n",
           (unsigned long long)vm.kernel_managed_addr,
           (unsigned long long)vm.kernel_managed_size,
           r, e, r < 0 ? strerror(e) : "ok");
    if (r < 0) { close(fd); return 2; }

    /* 2. CHANNEL_ALLOC (GR selector). */
    struct drm_nouveau_channel_alloc ca;
    memset(&ca, 0, sizeof(ca));
    ca.fb_ctxdma_handle = ~0u;
    ca.tt_ctxdma_handle = 0x01; /* NOUVEAU_FIFO_ENGINE_GR */
    r = ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &ca);
    e = errno;
    printf("[m1] CHANNEL_ALLOC: ret=%d errno=%d (%s) channel=%d "
           "pushbuf_domains=0x%x nr_subchan=%u notifier=0x%x\n",
           r, e, r < 0 ? strerror(e) : "ok", ca.channel,
           ca.pushbuf_domains, ca.nr_subchan, ca.notifier_handle);
    if (r < 0) { close(fd); return 3; }

    /* 2b. NVIF subchannel alloc (required before EXEC on Pascal). */
    {
        struct nvif_args a;
        memset(&a, 0, sizeof(a));
        a.ioctl.version = 0;
        a.ioctl.type = 0x02; /* NVIF_IOCTL_V0_NEW */
        a.ioctl.route = 0xff; /* NVIF_IOCTL_V0_ROUTE_HIDDEN */
        a.ioctl.token = (uint64_t)ca.channel;
        a.new.version = 0;
        a.new.route = 0x00; /* NVIF_IOCTL_V0_ROUTE_NVIF */
        a.new.handle = ((uint32_t)(0xbeef + ca.channel) << 16) | 0x00c0;
        a.new.oclass = 0xc1c0; /* PASCAL_COMPUTE_B */
        r = ioctl(fd, DRM_IOCTL_NOUVEAU_NVIF_TEST, &a);
        e = errno;
        printf("[m1] NVIF subchan alloc handle=0x%x oclass=0xc1c0: ret=%d "
               "errno=%d (%s)\n", a.new.handle, r, e, r < 0 ? strerror(e) : "ok");
        if (r < 0) { close(fd); return 3; }
    }

    /* 3. GEM_NEW pushbuf BO + output BO. */
    uint32_t push_handle, out_handle;
    uint64_t push_map, out_map;
    if (gem_new(fd, BO_LEN, NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE,
                &push_handle, &push_map) < 0) { close(fd); return 4; }
    if (gem_new(fd, BO_LEN, NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE,
                &out_handle, &out_map) < 0) { close(fd); return 4; }

    void *p = mmap(NULL, BO_LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                   (off_t)push_map);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[m1] mmap pushbuf: %s\n", strerror(errno));
        close(fd); return 5;
    }
    void *o = mmap(NULL, BO_LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                   (off_t)out_map);
    if (o == MAP_FAILED) {
        fprintf(stderr, "[m1] mmap output: %s\n", strerror(errno));
        close(fd); return 5;
    }
    memset(p, 0, BO_LEN);
    memset(o, 0xAA, BO_LEN);

    /* 4. Pushbuffer: SET_OBJECT subch1 -> compute class.
     * Method-header format A/B via env M1_FMT (decouple header from class):
     *   M1_FMT=2 (default): (2<<28)|(cnt<<16)|(subc<<13)|(mthd>>2)  [sm86 HW-proven]
     *   M1_FMT=3:           (3<<29)|(cnt<<16)|(subc<<13)|(mthd>>2)  [old sm61 guess] */
    uint32_t *pb = p;
    uint32_t cls = 0x0000c1c0;
    { const char *ev = getenv("M1_CLASS"); if (ev) cls = (uint32_t)strtoul(ev, NULL, 16); }
    uint32_t fmt = 2;
    { const char *ev = getenv("M1_FMT"); if (ev) fmt = (uint32_t)strtoul(ev, NULL, 10); }
    uint32_t top = (fmt == 3) ? ((uint32_t)3 << 29) : ((uint32_t)2 << 28);
    pb[0] = top | ((uint32_t)1 << 16) | ((uint32_t)1 << 13) | ((uint32_t)0x0000 >> 2);
    pb[1] = cls;
    printf("[m1] M1_FMT=%u M1_CLASS=%x pushbuf dwords:", fmt, cls);
    for (int i = 0; i < PUSH_DWORDS; i++) printf(" %08x", pb[i]);
    printf("\n");

    /* 5. VM_BIND pushbuf + output BOs at UMD VAs. */
    if (vm_bind_op(fd, push_handle, push_va, BO_LEN) < 0) { close(fd); return 6; }
    if (vm_bind_op(fd, out_handle, out_va, BO_LEN) < 0) { close(fd); return 6; }

    /* 6. EXEC: push the pushbuf VA. */
    struct drm_nouveau_exec_push ep;
    memset(&ep, 0, sizeof(ep));
    ep.va = push_va;
    ep.va_len = PUSH_DWORDS * 4;
    ep.flags = 0;
    struct drm_nouveau_exec ex;
    memset(&ex, 0, sizeof(ex));
    ex.channel = (uint32_t)ca.channel;
    ex.push_count = 1;
    ex.wait_count = 0;
    ex.sig_count = 0;
    ex.wait_ptr = 0;
    ex.sig_ptr = 0;
    ex.push_ptr = (uint64_t)(uintptr_t)&ep;
    r = ioctl(fd, DRM_IOCTL_NOUVEAU_EXEC, &ex);
    e = errno;
    printf("[m1] EXEC(channel=%d va=0x%llx va_len=%u): ret=%d errno=%d (%s)\n",
           ca.channel, (unsigned long long)push_va, ep.va_len,
           r, e, r < 0 ? strerror(e) : "ok");

    /* 7. Give the GPU time to run; then check journalctl -k for kills. */
    struct timespec ts = { 1, 0 };
    nanosleep(&ts, NULL);
    printf("[m1] slept 1s; check: journalctl -k | grep -iE 'killed|gr:|FAULT|xid'\n");

    munmap(p, BO_LEN);
    munmap(o, BO_LEN);
    close(fd);
    printf("[m1] done. Phase 1 verdict: EXEC ret=%d (see journalctl -k)\n", r);
    return r < 0 ? 7 : 0;
}
