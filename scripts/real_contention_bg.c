/* Real multi-threaded read/write SSD contention generator (no fio).
 * Modes:
 *   ckpt_mix : 8 direct random readers (64K/256K/1M) + 4 direct writers (1M + fdatasync every 64M)
 *   rag_mixed: 12 direct small random readers (16K/64K) + 2 direct WAL writers (64K + fdatasync every 8M)
 * Optional --shm <path> enables cooperative MoE QoS yielding (same protocol as bg_io_qos.py).
 * Prints JSON telemetry including exact inter-submission gap distribution (us).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static atomic_int g_stop = 0;
static atomic_int g_measure = 0;
static atomic_uint_fast64_t g_read_bytes = 0;
static atomic_uint_fast64_t g_write_bytes = 0;
static atomic_uint_fast64_t g_read_ops = 0;
static atomic_uint_fast64_t g_write_ops = 0;
static atomic_uint_fast64_t g_fsyncs = 0;
static atomic_uint_fast64_t g_throttles = 0;
static atomic_uint_fast64_t g_last_submit_ns = 0;
static atomic_uint_fast64_t g_max_gap_us = 0;
/* Log2-ish microsecond histogram buckets for inter-submission gap across all threads:
 * [0]=<10us, [1]=10-50us, [2]=50-200us, [3]=200-1000us, [4]=1-5ms, [5]=5-20ms, [6]=>=20ms */
static atomic_uint_fast64_t g_gap_hist[7];
static atomic_uint_fast64_t g_measure_start_ns = 0;

struct qos_shm {
    int32_t active;
    int32_t service;
    int32_t pad;
};
static volatile struct qos_shm *g_qos = NULL;
static int g_rw_asym_qos = 0;
static pthread_mutex_t g_sync_mu = PTHREAD_MUTEX_INITIALIZER;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline void record_submit_gap(void) {
    if (!atomic_load_explicit(&g_measure, memory_order_relaxed)) return;
    uint64_t t = now_ns();
    uint64_t prev = atomic_exchange_explicit(&g_last_submit_ns, t, memory_order_relaxed);
    if (prev == 0 || t <= prev) return;
    uint64_t gap_us = (t - prev) / 1000ULL;
    uint64_t cur_max = atomic_load_explicit(&g_max_gap_us, memory_order_relaxed);
    while (gap_us > cur_max &&
           !atomic_compare_exchange_weak_explicit(&g_max_gap_us, &cur_max, gap_us,
                                                  memory_order_relaxed, memory_order_relaxed)) {}
    int b = 6;
    if (gap_us < 10) b = 0;
    else if (gap_us < 50) b = 1;
    else if (gap_us < 200) b = 2;
    else if (gap_us < 1000) b = 3;
    else if (gap_us < 5000) b = 4;
    else if (gap_us < 20000) b = 5;
    atomic_fetch_add_explicit(&g_gap_hist[b], 1, memory_order_relaxed);
}

static inline void maybe_qos_yield(void) {
    if (!g_qos) return;
    int active = __atomic_load_n(&g_qos->active, __ATOMIC_RELAXED);
    int service = __atomic_load_n(&g_qos->service, __ATOMIC_RELAXED);
    if (active > 0 || service > 3200) {
        if (atomic_load_explicit(&g_measure, memory_order_relaxed)) {
            atomic_fetch_add_explicit(&g_throttles, 1, memory_order_relaxed);
        }
        struct timespec req = {0, 600000}; /* 0.6 ms yield during foreground MoE window */
        nanosleep(&req, NULL);
    }
}

static inline void maybe_qos_write_gate(void) {
    if (!g_qos) return;
    if (!g_rw_asym_qos) {
        maybe_qos_yield();
        return;
    }
    int waited_ms = 0;
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        int active = __atomic_load_n(&g_qos->active, __ATOMIC_RELAXED);
        int service = __atomic_load_n(&g_qos->service, __ATOMIC_RELAXED);
        if (active == 0 && service <= 3500) {
            return; /* Safe window: MoE idle and NVMe read latency healthy */
        }
        if (atomic_load_explicit(&g_measure, memory_order_relaxed)) {
            atomic_fetch_add_explicit(&g_throttles, 1, memory_order_relaxed);
        }
        int floor_ms = (service > 5000) ? 80 : 25;
        if (waited_ms >= floor_ms) {
            return; /* Non-starving throttled progress floor */
        }
        struct timespec req = {0, 2000000}; /* 2 ms gate poll */
        nanosleep(&req, NULL);
        waited_ms += 2;
    }
}

static void on_sigint(int sig) {
    (void)sig;
    atomic_store_explicit(&g_stop, 1, memory_order_relaxed);
}

static void on_sigusr1(int sig) {
    (void)sig;
    atomic_store_explicit(&g_read_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_write_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_read_ops, 0, memory_order_relaxed);
    atomic_store_explicit(&g_write_ops, 0, memory_order_relaxed);
    atomic_store_explicit(&g_fsyncs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_throttles, 0, memory_order_relaxed);
    atomic_store_explicit(&g_max_gap_us, 0, memory_order_relaxed);
    atomic_store_explicit(&g_last_submit_ns, 0, memory_order_relaxed);
    for (int i = 0; i < 7; ++i) atomic_store_explicit(&g_gap_hist[i], 0, memory_order_relaxed);
    atomic_store_explicit(&g_measure_start_ns, now_ns(), memory_order_relaxed);
    atomic_store_explicit(&g_measure, 1, memory_order_release);
}

struct reader_arg {
    int id;
    int fd;
    uint64_t file_size;
    int mode; /* 0=ckpt_mix (64K/256K/1M), 1=rag_mixed (16K/64K) */
};

static void *reader_thread(void *p) {
    struct reader_arg *a = (struct reader_arg *)p;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, 1 << 20) != 0) return NULL;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(a->id + 1) * 0xbf58476d1ce4e5b9ULL);
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        maybe_qos_yield();
        uint64_t r = xorshift64(&rng);
        size_t sz;
        if (a->mode == 0) {
            unsigned sel = (unsigned)(r % 10);
            sz = (sel < 3) ? (64 << 10) : (sel < 6) ? (256 << 10) : (1 << 20);
        } else {
            sz = ((r & 3) == 0) ? (64 << 10) : (16 << 10);
        }
        uint64_t max_blk = a->file_size / sz;
        uint64_t off = (xorshift64(&rng) % max_blk) * sz;
        record_submit_gap();
        ssize_t n = pread(a->fd, buf, sz, (off_t)off);
        if (n > 0 && atomic_load_explicit(&g_measure, memory_order_relaxed)) {
            atomic_fetch_add_explicit(&g_read_bytes, (uint64_t)n, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_read_ops, 1, memory_order_relaxed);
        }
    }
    free(buf);
    return NULL;
}

struct writer_arg {
    int id;
    char path[512];
    uint64_t file_size;
    size_t block_size;
    uint64_t fsync_interval_bytes;
};

static void *writer_thread(void *p) {
    struct writer_arg *a = (struct writer_arg *)p;
    int fd = open(a->path, O_RDWR | O_DIRECT);
    if (fd < 0) {
        perror("writer open");
        return NULL;
    }
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, a->block_size) != 0) {
        close(fd);
        return NULL;
    }
    memset(buf, 0xA5 ^ a->id, a->block_size);
    uint64_t off = 0;
    uint64_t since_sync = 0;
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        maybe_qos_write_gate();
        record_submit_gap();
        ssize_t n = pwrite(fd, buf, a->block_size, (off_t)off);
        if (n > 0) {
            off += (uint64_t)n;
            if (off + a->block_size > a->file_size) off = 0;
            since_sync += (uint64_t)n;
            if (atomic_load_explicit(&g_measure, memory_order_relaxed)) {
                atomic_fetch_add_explicit(&g_write_bytes, (uint64_t)n, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_write_ops, 1, memory_order_relaxed);
            }
            if (since_sync >= a->fsync_interval_bytes) {
                if (g_rw_asym_qos) {
                    maybe_qos_write_gate();
                    pthread_mutex_lock(&g_sync_mu);
                    fdatasync(fd);
                    pthread_mutex_unlock(&g_sync_mu);
                } else {
                    fdatasync(fd);
                }
                since_sync = 0;
                if (atomic_load_explicit(&g_measure, memory_order_relaxed)) {
                    atomic_fetch_add_explicit(&g_fsyncs, 1, memory_order_relaxed);
                }
            }
        }
    }
    free(buf);
    close(fd);
    return NULL;
}

static int prepare_write_file(const char *path, uint64_t size_bytes) {
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return -1;
    const size_t chunk = 4 << 20;
    void *buf = malloc(chunk);
    if (!buf) { close(fd); return -1; }
    memset(buf, 0x5A, chunk);
    uint64_t written = 0;
    while (written < size_bytes) {
        size_t todo = (size_bytes - written < chunk) ? (size_t)(size_bytes - written) : chunk;
        ssize_t n = write(fd, buf, todo);
        if (n <= 0) { free(buf); close(fd); return -1; }
        written += (uint64_t)n;
    }
    fdatasync(fd);
    free(buf);
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <ckpt_mix|rag_mixed> <read_file> <scratch_dir> [--shm <path>]\n", argv[0]);
        return 2;
    }
    const char *mode_str = argv[1];
    const char *read_file = argv[2];
    const char *scratch_dir = argv[3];
    const char *shm_path = NULL;
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--shm") == 0 && i + 1 < argc) shm_path = argv[++i];
        else if (strcmp(argv[i], "--rw-qos") == 0) g_rw_asym_qos = 1;
    }

    int mode = (strcmp(mode_str, "ckpt_mix") == 0) ? 0 : (strcmp(mode_str, "rag_mixed") == 0) ? 1 : -1;
    if (mode < 0) {
        fprintf(stderr, "Unknown mode: %s\n", mode_str);
        return 2;
    }

    if (shm_path) {
        int sfd = open(shm_path, O_RDONLY);
        if (sfd < 0) { perror("open shm"); return 1; }
        void *m = mmap(NULL, 64, PROT_READ, MAP_SHARED, sfd, 0);
        close(sfd);
        if (m == MAP_FAILED) { perror("mmap shm"); return 1; }
        g_qos = (volatile struct qos_shm *)m;
    }

    int rfd = open(read_file, O_RDONLY | O_DIRECT);
    if (rfd < 0) { perror("open read_file"); return 1; }
    struct stat st;
    if (fstat(rfd, &st) != 0) { perror("fstat"); return 1; }
    uint64_t rsize = (uint64_t)st.st_size;

    int n_readers = (mode == 0) ? 8 : 12;
    int n_writers = (mode == 0) ? 4 : 2;
    uint64_t w_file_size = (mode == 0) ? (512ULL << 20) : (256ULL << 20); /* 4x512M=2G or 2x256M=512M */
    size_t w_blk = (mode == 0) ? (1 << 20) : (64 << 10);
    uint64_t w_sync = (mode == 0) ? (64ULL << 20) : (8ULL << 20);

    mkdir(scratch_dir, 0755);
    struct writer_arg wargs[8];
    for (int i = 0; i < n_writers; ++i) {
        wargs[i].id = i;
        snprintf(wargs[i].path, sizeof(wargs[i].path), "%s/w_%s_%d.bin", scratch_dir, mode_str, i);
        wargs[i].file_size = w_file_size;
        wargs[i].block_size = w_blk;
        wargs[i].fsync_interval_bytes = w_sync;
        if (prepare_write_file(wargs[i].path, w_file_size) != 0) {
            perror("prepare_write_file");
            return 1;
        }
    }

    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);
    signal(SIGUSR1, on_sigusr1);

    atomic_store_explicit(&g_measure_start_ns, now_ns(), memory_order_relaxed);
    atomic_store_explicit(&g_measure, 1, memory_order_release);

    pthread_t rth[16], wth[8];
    struct reader_arg rargs[16];
    for (int i = 0; i < n_readers; ++i) {
        rargs[i].id = i;
        rargs[i].fd = rfd;
        rargs[i].file_size = rsize;
        rargs[i].mode = mode;
        pthread_create(&rth[i], NULL, reader_thread, &rargs[i]);
    }
    for (int i = 0; i < n_writers; ++i) {
        pthread_create(&wth[i], NULL, writer_thread, &wargs[i]);
    }

    for (int i = 0; i < n_readers; ++i) pthread_join(rth[i], NULL);
    for (int i = 0; i < n_writers; ++i) pthread_join(wth[i], NULL);

    uint64_t end_ns = now_ns();
    double secs = (double)(end_ns - atomic_load_explicit(&g_measure_start_ns, memory_order_relaxed)) / 1e9;
    if (secs < 1e-6) secs = 1e-6;
    uint64_t rb = atomic_load(&g_read_bytes);
    uint64_t wb = atomic_load(&g_write_bytes);
    uint64_t ro = atomic_load(&g_read_ops);
    uint64_t wo = atomic_load(&g_write_ops);
    uint64_t fs = atomic_load(&g_fsyncs);
    uint64_t th = atomic_load(&g_throttles);
    uint64_t mg = atomic_load(&g_max_gap_us);
    uint64_t h[7];
    for (int i = 0; i < 7; ++i) h[i] = atomic_load(&g_gap_hist[i]);

    for (int i = 0; i < n_writers; ++i) unlink(wargs[i].path);
    close(rfd);

    printf("{\"mode\":\"%s\",\"qos\":%s,\"seconds\":%.3f,"
           "\"read_bytes\":%llu,\"write_bytes\":%llu,"
           "\"read_MB_s\":%.2f,\"write_MB_s\":%.2f,\"total_MB_s\":%.2f,"
           "\"read_iops\":%.1f,\"write_iops\":%.1f,\"fsyncs\":%llu,\"throttles\":%llu,"
           "\"max_inter_submit_us\":%llu,"
           "\"inter_submit_hist_us\":{\"lt10\":%llu,\"10_50\":%llu,\"50_200\":%llu,\"200_1000\":%llu,\"1k_5k\":%llu,\"5k_20k\":%llu,\"ge20k\":%llu}}\n",
           mode_str, shm_path ? "true" : "false", secs,
           (unsigned long long)rb, (unsigned long long)wb,
           (double)rb / secs / 1e6, (double)wb / secs / 1e6, (double)(rb + wb) / secs / 1e6,
           (double)ro / secs, (double)wo / secs, (unsigned long long)fs, (unsigned long long)th,
           (unsigned long long)mg,
           (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2],
           (unsigned long long)h[3], (unsigned long long)h[4], (unsigned long long)h[5], (unsigned long long)h[6]);
    return 0;
}
