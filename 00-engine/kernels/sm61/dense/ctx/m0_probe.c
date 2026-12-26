/*
 * m0_probe.c — M0 gate for the nouveau/DRM driver layer (Plan A).
 *
 * Proves the basic DRM path on GP102 (Tesla P40) BEFORE any NASM work:
 *   open nouveau render node -> GEM_NEW a BO -> mmap it -> CPU-clear -> verify.
 *
 * GPU0 (04:00.0) is on nouveau (DRM minor 3 -> /dev/dri/renderD131).
 * GPU1 (aa:00.0) stays on nvidia — do NOT point this at it.
 * The nouveau-specific ioctl (DRM_IOCTL_NOUVEAU_GEM_NEW) only succeeds on a
 * nouveau node, so opening the wrong node fails loudly (ENOTTY/EINVAL).
 *
 * Build:  gcc -O2 -Wall -o m0_probe m0_probe.c
 * Run:    ./m0_probe [render-node]     (default /dev/dri/renderD131)
 * Exit:   0 = PASS, non-zero = which step failed.
 *
 * Struct/ioctl definitions come from the installed uapi header so field types
 * match kernel 7.0.0-44 exactly (do NOT hand-roll them).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

#ifndef NOUVEAU_GEM_DOMAIN_CPU
#define NOUVEAU_GEM_DOMAIN_CPU (1 << 0)
#endif
#ifndef NOUVEAU_GEM_DOMAIN_GART
#define NOUVEAU_GEM_DOMAIN_GART (1 << 2)
#endif
#ifndef NOUVEAU_GEM_DOMAIN_MAPPABLE
#define NOUVEAU_GEM_DOMAIN_MAPPABLE (1 << 3)
#endif

#define BO_LEN 4096

int main(int argc, char **argv)
{
    const char *node = (argc > 1) ? argv[1] : "/dev/dri/renderD131";
    /* domain: GART|MAPPABLE (CPU-mappable + GPU-accessible — what the engine
     * will use). NOTE: nouveau_gem_new REJECTS CPU-only domain (EINVAL) on
     * nv50+ — GEM_NEW requires VRAM or GART (kernel source nouveau_gem_new). */
    unsigned int domain = NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE;

    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "[m0] open %s: %s\n", node, strerror(errno));
        return 1;
    }
    printf("[m0] opened %s (fd=%d), domain=0x%x\n", node, fd, domain);

    /* --- GEM_NEW: allocate one BO --- */
    struct drm_nouveau_gem_new gn;
    memset(&gn, 0, sizeof(gn));
    gn.info.size   = BO_LEN;
    gn.info.domain = domain;
    gn.channel_hint = 0;   /* no specific channel */
    gn.align        = 0;   /* driver default */
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn) < 0) {
        fprintf(stderr,
                "[m0] GEM_NEW failed: %s (errno=%d) — wrong node (must be nouveau)?\n",
                strerror(errno), errno);
        close(fd);
        return 2;
    }
    printf("[m0] GEM_NEW ok: handle=%u size=%llu offset=0x%llx map_handle=0x%llx\n",
           gn.info.handle, (unsigned long long)gn.info.size,
           (unsigned long long)gn.info.offset,
           (unsigned long long)gn.info.map_handle);
    if (gn.info.handle == 0) {
        fprintf(stderr, "[m0] GEM_NEW returned handle=0 — unexpected\n");
        close(fd);
        return 2;
    }

    /* --- mmap the BO via map_handle (drm_gem_ttm_mmap; vma_node offset) --- */
    void *p = mmap(NULL, BO_LEN, PROT_READ | PROT_WRITE, MAP_SHARED,
                   fd, (off_t)gn.info.map_handle);
    if (p == MAP_FAILED) {
        fprintf(stderr, "[m0] mmap(map_handle=0x%llx): %s\n",
                (unsigned long long)gn.info.map_handle, strerror(errno));
        close(fd);
        return 3;
    }
    printf("[m0] mmap ok at %p\n", p);

    /* --- clear (CPU write) + readback verify --- */
    memset(p, 0xAA, BO_LEN);
    int ok = 1;
    for (int i = 0; i < BO_LEN; i++)
        if (((unsigned char *)p)[i] != 0xAA) { ok = 0; fprintf(stderr, "[m0] mismatch @%d\n", i); break; }
    munmap(p, BO_LEN);

    printf("[m0] %s\n", ok ? "PASS — BO alloc + mmap + clear verified"
                             : "FAIL — readback mismatch");
    close(fd);
    return ok ? 0 : 4;
}
