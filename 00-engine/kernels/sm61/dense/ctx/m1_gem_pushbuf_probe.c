/* GEM_PUSHBUF path probe: CHANNEL_ALLOC -> GEM_NEW -> GEM_PUSHBUF.
 * No VM_INIT (GEM_PUSHBUF returns -ENOSYS if uvmm initialised). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

#define HDR(subc, mthd, cnt) \
    (((uint32_t)3 << 29) | ((uint32_t)(cnt) << 16) | \
     ((uint32_t)(subc) << 13) | (((uint32_t)(mthd) >> 2) & 0xfff))

int main(int argc, char **argv) {
    const char *node = argc > 1 ? argv[1] : "/dev/dri/renderD131";
    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd < 0) { fprintf(stderr, "open: %s\n", strerror(errno)); return 1; }
    struct drm_nouveau_channel_alloc ca; memset(&ca, 0, sizeof(ca));
    ca.fb_ctxdma_handle = ~0u; ca.tt_ctxdma_handle = 0x01;
    int r = ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &ca);
    printf("[gp] CHANNEL_ALLOC ret=%d errno=%d channel=%d domains=0x%x nr_subchan=%u notifier=0x%x\n",
           r, errno, ca.channel, ca.pushbuf_domains, ca.nr_subchan, ca.notifier_handle);
    if (r < 0) return 2;
    struct drm_nouveau_gem_new gn; memset(&gn, 0, sizeof(gn));
    gn.info.size = 4096; gn.info.domain = NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE;
    r = ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn);
    printf("[gp] GEM_NEW ret=%d errno=%d handle=%u offset=0x%llx map=0x%llx\n",
           r, errno, gn.info.handle, (unsigned long long)gn.info.offset, (unsigned long long)gn.info.map_handle);
    if (r < 0) return 3;
    void *p = mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, fd, (off_t)gn.info.map_handle);
    if (p == MAP_FAILED) { fprintf(stderr, "mmap: %s\n", strerror(errno)); return 4; }
    uint32_t *pb = p; memset(p, 0, 4096);
    pb[0] = HDR(1, 0x0000, 1); pb[1] = 0x0000c0c0;
    pb[2] = HDR(1, 0x0000, 1); pb[3] = 0x00000000;
    printf("[gp] pushbuf: %08x %08x %08x %08x\n", pb[0], pb[1], pb[2], pb[3]);
    struct drm_nouveau_gem_pushbuf_push push; memset(&push, 0, sizeof(push));
    push.bo_index = 0; push.offset = 0; push.length = 16;
    struct drm_nouveau_gem_pushbuf_bo bo; memset(&bo, 0, sizeof(bo));
    bo.handle = gn.info.handle;
    bo.read_domains = NOUVEAU_GEM_DOMAIN_GART;
    bo.write_domains = NOUVEAU_GEM_DOMAIN_GART;
    bo.valid_domains = NOUVEAU_GEM_DOMAIN_GART;
    bo.presumed.offset = gn.info.offset;
    bo.presumed.domain = NOUVEAU_GEM_DOMAIN_GART;
    bo.presumed.valid = 1;
    struct drm_nouveau_gem_pushbuf req; memset(&req, 0, sizeof(req));
    req.channel = ca.channel; req.nr_push = 1; req.push = (uint64_t)(uintptr_t)&push;
    req.nr_buffers = 1; req.buffers = (uint64_t)(uintptr_t)&bo;
    req.nr_relocs = 0; req.relocs = 0;
    r = ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_PUSHBUF, &req);
    printf("[gp] GEM_PUSHBUF ret=%d errno=%d suffix0=0x%x suffix1=0x%x\n", r, errno, req.suffix0, req.suffix1);
    struct timespec ts = {1, 0}; nanosleep(&ts, NULL);
    printf("[gp] slept 1s\n");
    close(fd);
    return r < 0 ? 5 : 0;
}
