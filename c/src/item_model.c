#include "internal.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

struct rw_item_model {
    size_t items;
    rw_matrix weights;
};

void rw_item_model_free(rw_item_model *m) {
    if (m) {
        rw_matrix_free(&m->weights);
        free(m);
    }
}

rw_csc rw_item_view(const rw_item_model *m) {
    if (!m) return (rw_csc){0};
    const rw_matrix *w = &m->weights;
    return (rw_csc){m->items, m->items, w->nnz, w->ptr, w->index, w->value};
}

typedef struct {
    size_t row, col;
    double value;
} entry;

static char *skip_space(char *p) {
    while (isspace((unsigned char)*p)) ++p;
    return p;
}

static rw_status parse(FILE *file, size_t items, entry **entries, size_t *count) {
    char *line = NULL;
    size_t row = 0, size = 0, capacity = 0;
    ssize_t length;
    rw_status status = RW_INVALID;
    while ((length = getline(&line, &size, file)) >= 0) {
        if (row >= items || memchr(line, 0, (size_t)length)) goto done;
        char *p = skip_space(line);
        while (*p) {
            char *end;
            errno = 0;
            uintmax_t id = strtoumax(p, &end, 10);
            if (*p == '-' || p == end || errno || !id || id > items ||
                !isspace((unsigned char)*end)) goto done;
            p = skip_space(end);
            errno = 0;
            double weight = strtod(p, &end);
            /* Julia rejects underflow to zero but accepts nonzero subnormals. */
            if (p == end || !isfinite(weight) || weight < 0 || (errno == ERANGE && !weight) ||
                (*end && !isspace((unsigned char)*end))) goto done;
            if (*count == capacity) {
                if (capacity > SIZE_MAX / sizeof(entry) / 2) {
                    status = RW_NOMEM;
                    goto done;
                }
                capacity = capacity ? 2 * capacity : 64;
                entry *next = realloc(*entries, capacity * sizeof(*next));
                if (!next) {
                    status = RW_NOMEM;
                    goto done;
                }
                *entries = next;
            }
            (*entries)[(*count)++] = (entry){row, (size_t)id - 1, weight};
            p = skip_space(end);
        }
        ++row;
    }
    status = feof(file) && !ferror(file) ? RW_OK : RW_IO;
done:
    free(line);
    return status;
}

/* Scatter in input order. Equal (row, column) pairs now sit next to one
 * another even when other column IDs separate them on the same line. */
static rw_status assemble(rw_matrix *w, size_t items, const entry *entries, size_t count) {
    if (!rw_matrix_init(w, items, count)) return RW_NOMEM;
    size_t *next = rw_alloc(items, sizeof(*next));
    if (!next) return RW_NOMEM;
    for (size_t i = 0; i < count; ++i) ++w->ptr[entries[i].col + 1];
    for (size_t j = 0; j < items; ++j) w->ptr[j + 1] += w->ptr[j];
    memcpy(next, w->ptr, items * sizeof(*next));
    for (size_t i = 0; i < count; ++i) {
        size_t pos = next[entries[i].col]++;
        w->index[pos] = entries[i].row;
        w->value[pos] = entries[i].value;
    }
    free(next);
    for (size_t j = 0; j < items; ++j) {
        size_t start = w->ptr[j];
        w->ptr[j] = w->nnz;
        for (size_t t = start; t < w->ptr[j + 1]; ++t) {
            if (w->nnz > w->ptr[j] && w->index[w->nnz - 1] == w->index[t]) {
                w->value[w->nnz - 1] += w->value[t];
                if (!isfinite(w->value[w->nnz - 1])) return RW_INVALID;
            } else {
                w->index[w->nnz] = w->index[t];
                w->value[w->nnz++] = w->value[t];
            }
        }
    }
    w->ptr[items] = w->nnz;
    return RW_OK;
}

rw_status rw_read_item_model(rw_item_model **out, const char *path, size_t items) {
    if (!out) return RW_INVALID;
    *out = NULL;
    if (!path || !items || items >= SIZE_MAX / sizeof(size_t)) return RW_INVALID;
    FILE *file = fopen(path, "r");
    if (!file) return RW_IO;
    entry *entries = NULL;
    size_t count = 0;
    rw_status status = parse(file, items, &entries, &count);
    if (fclose(file) && status == RW_OK) status = RW_IO;
    if (status == RW_OK) {
        rw_item_model *m = rw_zero(1, sizeof(*m));
        if (m) {
            m->items = items;
            status = assemble(&m->weights, items, entries, count);
            if (status == RW_OK) *out = m;
            else rw_item_model_free(m);
        } else status = RW_NOMEM;
    }
    free(entries);
    return status;
}
