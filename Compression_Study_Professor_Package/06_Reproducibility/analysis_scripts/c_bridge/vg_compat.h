#ifndef COMPRESSION_ANALYSIS_VG_COMPAT_H
#define COMPRESSION_ANALYSIS_VG_COMPAT_H

#include <stddef.h>
#include <stdlib.h>

static inline void *ca_vg_malloc(const char *tag, size_t size) {
    (void)tag;
    return malloc(size);
}

static inline void ca_vg_free(void *ptr) {
    free(ptr);
}

static inline void ca_vg_exit(int status) {
    exit(status);
}

#define VG_(name) ca_vg_##name

#endif

