/* Step-isolation probe: argv[1]=step (1=VM_INIT+CHANNEL_ALLOC only,
 * 2=+GEM_NEW, 3=+VM_BIND, 4=+EXEC). Sleeps 1s, prints all ret/errno. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

int main(int argc, char **argv) {
    int step = argc > 1 ? atoi(argv[1]) : 1;
    const char *node = argc > 2 ? argv[2] : "/dev/dri/renderD131";
    int fd = open(node, O_RDWR | O_CLOEXEC);
    if (fd < 0) { fprintf(stderr, "open: %s\n", strerror(errno)); return 1; }
    struct drm_nouveau_vm_init vm; memset(&vm, 0, sizeof(vm));
    vm.kernel_managed_addr = 1ULL << 39; vm.kernel_managed_size = 1ULL << 39;
    int r = ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &vm);
    printf("[step%d] VM_INIT ret=%d errno=%d\n", step, r, errno);
    if (r < 0) return 2;
    struct drm_nouveau_channel_alloc ca; memset(&ca, 0, sizeof(ca));
    ca.fb_ctxdma_handle = ~0u; ca.tt_ctxdma_handle = 0x01;
    r = ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &ca);
    printf("[step%d] CHANNEL_ALLOC ret=%d errno=%d channel=%d domains=0x%x nr_subchan=%u notifier=0x%x\n",
           step, r, errno, ca.channel, ca.pushbuf_domains, ca.nr_subchan, ca.notifier_handle);
    if (r < 0) return 3;
    uint32_t h1 = 0, h2 = 0; uint64_t m1 = 0, m2 = 0;
    if (step >= 2) {
        struct drm_nouveau_gem_new gn; memset(&gn, 0, sizeof(gn));
        gn.info.size = 4096; gn.info.domain = NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE;
        r = ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn);
        printf("[step%d] GEM_NEW#1 ret=%d errno=%d handle=%u offset=0x%llx map=0x%llx\n",
               step, r, errno, gn.info.handle, (unsigned long long)gn.info.offset, (unsigned long long)gn.info.map_handle);
        h1 = gn.info.handle; m1 = gn.info.map_handle;
        memset(&gn, 0, sizeof(gn));
        gn.info.size = 4096; gn.info.domain = NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE;
        r = ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn);
        printf("[step%d] GEM_NEW#2 ret=%d errno=%d handle=%u offset=0x%llx map=0x%llx\n",
               step, r, errno, gn.info.handle, (unsigned long long)gn.info.offset, (unsigned long long)gn.info.map_handle);
        h2 = gn.info.handle; m2 = gn.info.map_handle;
        void *p = mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, fd, (off_t)m1);
        printf("[step%d] mmap#1=%p errno=%d\n", step, p, errno);
        if (p != MAP_FAILED) { memset(p, 0, 4096); }
        void *o = mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_SHARED, fd, (off_t)m2);
        printf("[step%d] mmap#2=%p errno=%d\n", step, o, errno);
        if (o != MAP_FAILED) memset(o, 0xAA, 4096);
        if (step >= 3) {
            struct drm_nouveau_vm_bind_op op; memset(&op, 0, sizeof(op));
            op.op = DRM_NOUVEAU_VM_BIND_OP_MAP; op.handle = h1; op.addr = 0x100000000ULL; op.range = 4096;
            struct drm_nouveau_vm_bind vb; memset(&vb, 0, sizeof(vb));
            vb.op_count = 1; vb.op_ptr = (uint64_t)(uintptr_t)&op;
            r = ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &vb);
            printf("[step%d] VM_BIND#1 ret=%d errno=%d\n", step, r, errno);
            memset(&op, 0, sizeof(op));
            op.op = DRM_NOUVEAU_VM_BIND_OP_MAP; op.handle = h2; op.addr = 0x100001000ULL; op.range = 4096;
            r = ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &vb);
            printf("[step%d] VM_BIND#2 ret=%d errno=%d\n", step, r, errno);
            if (step >= 4) {
                struct drm_nouveau_exec_push ep; memset(&ep, 0, sizeof(ep));
                ep.va = 0x100000000ULL; ep.va_len = 16;
                struct drm_nouveau_exec ex; memset(&ex, 0, sizeof(ex));
                ex.channel = ca.channel; ex.push_count = 1; ex.push_ptr = (uint64_t)(uintptr_t)&ep;
                r = ioctl(fd, DRM_IOCTL_NOUVEAU_EXEC, &ex);
                printf("[step%d] EXEC ret=%d errno=%d\n", step, r, errno);
            }
        }
    }
    struct timespec ts = {1, 0}; nanosleep(&ts, NULL);
    printf("[step%d] slept 1s, done\n", step);
    close(fd);
    return 0;
}
