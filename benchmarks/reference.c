#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { N = 65536 };
static double inv[N], c[N], lower[N], upper[N], z[N], y[N];

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(void) {
    for (int i = 0; i < N; ++i) {
        inv[i] = 1.0 / (2.0 + (i % 7) / 4.0);
        c[i] = (i % 257) / 32.0 - 4.0;
        lower[i] = -1.0;
        upper[i] = 1.0;
    }
    for (int run = 0; run < 13; ++run) {
        memset(z, 0, sizeof z);
        memset(y, 0, sizeof y);
        uint64_t start = now();
        for (int base = 0; base < N; base += 256) {
            for (int k = 0; k < 64; ++k) {
                for (int i = base; i < base + 256; ++i) {
                    double w = (z[i] - y[i] + c[i]) * inv[i] + y[i];
                    z[i] = fmin(fmax(w, lower[i]), upper[i]);
                    y[i] = w - z[i];
                }
            }
        }
        uint64_t duration = now() - start;
        uint64_t hash = UINT64_C(14695981039346656037);
        for (int i = 0; i < 2 * N; ++i) {
            uint64_t bits;
            memcpy(&bits, i < N ? &z[i] : &y[i - N], sizeof bits);
            hash = (hash ^ bits) * UINT64_C(1099511628211);
        }
        if (run >= 2)
            printf("%" PRIu64 " %016" PRIx64 "\n", duration, hash);
    }
    return 0;
}
