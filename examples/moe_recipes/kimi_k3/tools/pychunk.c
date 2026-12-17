#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

/*
 * 2-slot per-thread hysteresis cache STRICTLY for CPython 3.12 interpreter datastack chunks
 * (_Py_DATA_STACK_CHUNK_SIZE == 16384).
 *
 * Caller-address filtering: at library load time, record the executable PT_LOAD address ranges
 * of the main python binary (and libpython if dynamically linked). Only mmap/munmap calls whose
 * return address falls inside python/libpython are eligible for caching — LLVM/MLIR JIT, CUDA,
 * NCCL, UCX, etc. are NEVER intercepted (prevents caching mprotect(PROT_READ|PROT_EXEC) JIT pages
 * on 4KB-page x86_64).
 */

#define CHUNK_SZ 16384UL
#define CACHE_CAP 2
#define TRACK_CAP 16
#define MAX_RANGES 16

typedef void *(*mmap_fn)(void *, size_t, int, int, int, off_t);
typedef int (*munmap_fn)(void *, size_t);

static mmap_fn real_mmap = NULL;
static munmap_fn real_munmap = NULL;
static pthread_key_t tls_key;
static pthread_once_t key_once = PTHREAD_ONCE_INIT;

typedef struct { uintptr_t lo, hi; } range_t;
static range_t py_ranges[MAX_RANGES];
static int py_ranges_n = 0;

typedef struct {
    void *cache[CACHE_CAP];
    int cache_n;
    void *owned[TRACK_CAP];
    int owned_n;
    int registered;
} tls_state_t;

static __thread tls_state_t tls = {{0}, 0, {0}, 0, 0};

static int phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size; (void)data;
    int is_py = 0;
    if (!info->dlpi_name || info->dlpi_name[0] == '\0') {
        /* Main executable: check /proc/self/exe contains "python" */
        char exe[256];
        ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) {
            exe[n] = '\0';
            if (strstr(exe, "python") != NULL) is_py = 1;
        }
    } else if (strstr(info->dlpi_name, "libpython") != NULL) {
        is_py = 1;
    }
    if (!is_py) return 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) *p = &info->dlpi_phdr[i];
        if (p->p_type == PT_LOAD && (p->p_flags & PF_X) && py_ranges_n < MAX_RANGES) {
            py_ranges[py_ranges_n].lo = (uintptr_t)info->dlpi_addr + p->p_vaddr;
            py_ranges[py_ranges_n].hi = (uintptr_t)info->dlpi_addr + p->p_vaddr + p->p_memsz;
            py_ranges_n++;
        }
    }
    return 0;
}

static inline int from_python(void *ret_addr) {
    uintptr_t ip = (uintptr_t)ret_addr;
    for (int i = 0; i < py_ranges_n; ++i) {
        if (ip >= py_ranges[i].lo && ip < py_ranges[i].hi) return 1;
    }
    return 0;
}

static inline void *raw_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (real_mmap) return real_mmap(addr, len, prot, flags, fd, off);
    return (void *)syscall(SYS_mmap, addr, len, prot, flags, fd, off);
}

static inline int raw_munmap(void *addr, size_t len) {
    if (real_munmap) return real_munmap(addr, len);
    return (int)syscall(SYS_munmap, addr, len);
}

static void tls_cleanup(void *arg) {
    tls_state_t *st = (tls_state_t *)arg;
    if (!st) return;
    for (int i = 0; i < st->cache_n; ++i) {
        if (st->cache[i]) {
            raw_munmap(st->cache[i], CHUNK_SZ);
            st->cache[i] = NULL;
        }
    }
    st->cache_n = 0;
    st->owned_n = 0;
}

static void make_key(void) {
    pthread_key_create(&tls_key, tls_cleanup);
}

__attribute__((constructor))
static void pychunk_init(void) {
    real_mmap = (mmap_fn)dlsym(RTLD_NEXT, "mmap");
    real_munmap = (munmap_fn)dlsym(RTLD_NEXT, "munmap");
    pthread_once(&key_once, make_key);
    dl_iterate_phdr(phdr_cb, NULL);
}

static void track_owned(void *p) {
    for (int i = 0; i < tls.owned_n; ++i)
        if (tls.owned[i] == p) return;
    if (tls.owned_n < TRACK_CAP) tls.owned[tls.owned_n++] = p;
}

static int untrack_owned(void *p) {
    for (int i = 0; i < tls.owned_n; ++i) {
        if (tls.owned[i] == p) {
            tls.owned[i] = tls.owned[--tls.owned_n];
            return 1;
        }
    }
    return 0;
}

static int is_owned(void *p) {
    for (int i = 0; i < tls.owned_n; ++i)
        if (tls.owned[i] == p) return 1;
    return 0;
}

static void *pychunk_mmap_impl(void *ret_addr, void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    if (length == CHUNK_SZ && addr == NULL && fd == -1 && offset == 0 &&
        prot == (PROT_READ | PROT_WRITE) &&
        flags == (MAP_PRIVATE | MAP_ANONYMOUS) &&
        from_python(ret_addr)) {
        if (tls.cache_n > 0) return tls.cache[--tls.cache_n];
        void *p = raw_mmap(addr, length, prot, flags, fd, offset);
        if (p != MAP_FAILED) {
            if (!tls.registered) {
                pthread_once(&key_once, make_key);
                pthread_setspecific(tls_key, &tls);
                tls.registered = 1;
            }
            track_owned(p);
        }
        return p;
    }
    return raw_mmap(addr, length, prot, flags, fd, offset);
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    return pychunk_mmap_impl(__builtin_return_address(0), addr, length, prot, flags, fd, offset);
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off64_t offset) {
    return pychunk_mmap_impl(__builtin_return_address(0), addr, length, prot, flags, fd, (off_t)offset);
}

int munmap(void *addr, size_t length) {
    if (length == CHUNK_SZ && from_python(__builtin_return_address(0)) && is_owned(addr)) {
        if (tls.cache_n < CACHE_CAP) {
            tls.cache[tls.cache_n++] = addr;
            return 0;
        }
        untrack_owned(addr);
    }
    return raw_munmap(addr, length);
}
