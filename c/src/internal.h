#ifndef RW_INTERNAL_H
#define RW_INTERNAL_H

#include "recwalk.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    size_t nnz;
    size_t *ptr, *index;
    double *value;
} rw_matrix;

struct rw_model {
    size_t users, items;
    rw_matrix p, pt; /* Incoming and outgoing adjacency, respectively. */
};

/* Check both matrix dimensions and element size before multiplying.
 * Arrays with zero elements may be represented by NULL. */
static inline void *rw_alloc(size_t count, size_t size) {
    return size && count <= SIZE_MAX / size ? malloc(count * size) : NULL;
}

static inline void *rw_zero(size_t count, size_t size) {
    return size && count <= SIZE_MAX / size ? calloc(count, size) : NULL;
}

#if defined(__GNUC__) && defined(recwalk_EXPORTS)
#define RW_PRIVATE __attribute__((visibility("hidden")))
#else
#define RW_PRIVATE
#endif

RW_PRIVATE
rw_status rw_check_batch(size_t nusers, size_t nitems, const size_t *users, size_t count,
                         const size_t *candidates, size_t rows, const double *scores);
RW_PRIVATE int rw_matrix_init(rw_matrix *a, size_t cols, size_t capacity);
RW_PRIVATE void rw_matrix_free(rw_matrix *matrix);
#endif
