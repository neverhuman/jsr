#include <stdio.h>
#include <stdlib.h>
#include <time.h>
/* memlat MB: DRAM load-to-use latency. A random cyclic pointer chase over MB megabytes (64-byte
 * lines, one dependent load per step); prints ns per load. Built and run by bench-cpuset.sh memlat.
 * 8 MB stays in one CCX L3 (~13 ns on xbabe0); 1024 MB measures DRAM. */
int main(int c, char **v) {
    size_t mb = c > 1 ? atol(v[1]) : 1024, n = mb * 1024 * 1024 / 64, i;
    size_t *idx = malloc(n * sizeof *idx); char *buf = aligned_alloc(64, n * 64);
    for (i = 0; i < n; i++) idx[i] = i;
    srand(7); for (i = n - 1; i > 0; i--) { size_t j = ((size_t)rand() << 31 ^ rand()) % (i + 1), t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    for (i = 0; i < n; i++) *(void **)(buf + idx[i] * 64) = buf + idx[(i + 1) % n] * 64;
    void **p = (void **)(buf + idx[0] * 64); size_t steps = 20000000;
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    for (i = 0; i < steps; i++) p = (void **)*p;
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%zu MB: %.1f ns/load (%p)\n", mb, ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / steps, (void *)p);
    return 0;
}
