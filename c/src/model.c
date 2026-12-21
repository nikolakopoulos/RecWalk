#include "internal.h"

#include <math.h>
#include <string.h>

const char *rw_strerror(rw_status status) {
    switch (status) {
    case RW_OK: return "success";
    case RW_INVALID: return "invalid argument or weight";
    case RW_NOMEM: return "insufficient memory";
    case RW_NO_CONVERGENCE: return "PageRank iteration limit exceeded";
    case RW_LAPACK: return "LAPACK factorization or solve failed";
    case RW_IO: return "could not read item model";
    case RW_THREAD: return "worker thread failure";
    }
    return "unknown RecWalk status";
}

void rw_matrix_free(rw_matrix *a) {
    free(a->ptr);
    free(a->index);
    free(a->value);
}

int rw_matrix_init(rw_matrix *a, size_t cols, size_t capacity) {
    if (cols == SIZE_MAX) return 0;
    a->ptr = rw_zero(cols + 1, sizeof(*a->ptr));
    a->index = rw_alloc(capacity, sizeof(*a->index));
    a->value = rw_alloc(capacity, sizeof(*a->value));
    return a->ptr && (!capacity || (a->index && a->value));
}

void rw_model_free(rw_model *m) {
    if (m) {
        rw_matrix_free(&m->p);
        rw_matrix_free(&m->pt);
        free(m);
    }
}

size_t rw_users(const rw_model *m) { return m ? m->users : 0; }
size_t rw_items(const rw_model *m) { return m ? m->items : 0; }

rw_csc rw_transition(const rw_model *m) {
    if (!m) return (rw_csc){0};
    size_t nodes = m->users + m->items;
    return (rw_csc){nodes, nodes, m->p.nnz, m->p.ptr, m->p.index, m->p.value};
}

/* Validate the CSC structure before using any index. Accumulate in the
 * same order as sparse row reduction in Julia, including explicit zeros. */
static int sum_weights(const rw_csc *a, double *row, double *col) {
    if (!a->ptr || a->ptr[0] != 0 || a->ptr[a->cols] != a->nnz ||
        (a->nnz && (!a->index || !a->value))) return 0;
    for (size_t j = 0; j < a->cols; ++j) {
        size_t lo = a->ptr[j], hi = a->ptr[j + 1];
        if (hi < lo || hi > a->nnz) return 0;
        for (size_t t = lo; t < hi; ++t) {
            size_t i = a->index[t];
            double v = a->value[t];
            if (i >= a->rows || (t > lo && i <= a->index[t - 1]) ||
                !(v >= 0 && isfinite(v))) return 0;
            row[i] += v;
            if (col) col[j] += v;
        }
    }
    for (size_t i = 0; i < a->rows; ++i)
        if (!isfinite(row[i])) return 0;
    if (col)
        for (size_t j = 0; j < a->cols; ++j)
            if (!isfinite(col[j])) return 0;
    return 1;
}

static void append(rw_matrix *p, size_t source, double probability) {
    if (probability > 0) {
        p->index[p->nnz] = source;
        p->value[p->nnz++] = probability;
    }
}

/* Merge the residual diagonal into W's sorted column. The isolated-node
 * correction is added after scaling, as in the Julia block matrix. */
static void item_column(rw_matrix *p, size_t n, const rw_csc *w, size_t j,
                        double degree, double maximum, double alpha, int isolated) {
    size_t t = w->ptr[j], end = w->ptr[j + 1];
    double stay = 1.0;
    if (maximum > 0) {
        while (t < end && w->index[t] < j) {
            append(p, n + w->index[t], (1 - alpha) * (w->value[t] / maximum));
            ++t;
        }
        stay -= degree / maximum;
        if (t < end && w->index[t] == j) stay += w->value[t++] / maximum;
        while (t < end && w->value[t] == 0) ++t;
    } else {
        t = end;
    }
    append(p, n + j, (1 - alpha) * stay + (isolated ? alpha : 0));
    for (; t < end; ++t)
        append(p, n + w->index[t], (1 - alpha) * (w->value[t] / maximum));
}

static void build_transition(rw_model *m, const rw_csc *r, const rw_csc *w, double a,
                             const double *user, const double *item, const double *degree,
                             size_t *next) {
    size_t n = m->users;
    rw_matrix *p = &m->p;
    double maximum = 0;
    /* Reserve exact column lengths for item-to-user edges, including
     * cases where a positive weight underflows during normalization. */
    for (size_t j = 0; j < m->items; ++j) {
        if (degree[j] > maximum) maximum = degree[j];
        if (item[j] > 0)
            for (size_t t = r->ptr[j]; t < r->ptr[j + 1]; ++t)
                if (a * (r->value[t] / item[j]) > 0) ++p->ptr[r->index[t] + 1];
    }
    for (size_t i = 0; i < n; ++i) {
        append(p, i, user[i] > 0 ? 1 - a : 1);
        next[i] = p->nnz;
        p->nnz += p->ptr[i + 1];
        p->ptr[i + 1] = p->nnz;
    }

    for (size_t j = 0; j < m->items; ++j) {
        for (size_t t = r->ptr[j]; t < r->ptr[j + 1]; ++t) {
            double v = r->value[t];
            if (!v) continue;
            size_t i = r->index[t];
            append(p, i, a * (v / user[i]));
            double back = a * (v / item[j]);
            if (back > 0) {
                size_t pos = next[i]++;
                p->index[pos] = n + j;
                p->value[pos] = back;
            }
        }
        item_column(p, n, w, j, degree[j], maximum, a, item[j] == 0);
        p->ptr[n + j + 1] = p->nnz;
    }
}

static void transpose(rw_model *m, size_t *next) {
    rw_matrix *pt = &m->pt;
    const rw_matrix *p = &m->p;
    size_t nodes = m->users + m->items;
    pt->nnz = p->nnz;
    for (size_t t = 0; t < p->nnz; ++t) ++pt->ptr[p->index[t] + 1];
    for (size_t i = 0; i < nodes; ++i) pt->ptr[i + 1] += pt->ptr[i];
    memcpy(next, pt->ptr, nodes * sizeof(*next));
    for (size_t j = 0; j < nodes; ++j) {
        for (size_t t = p->ptr[j]; t < p->ptr[j + 1]; ++t) {
            size_t pos = next[p->index[t]]++;
            pt->index[pos] = j;
            pt->value[pos] = p->value[t];
        }
    }
}

rw_status rw_fit(rw_model **out, const rw_csc *r, const rw_csc *w, double alpha) {
    if (!out) return RW_INVALID;
    *out = NULL;
    if (!r || !w || !r->rows || !r->cols || w->cols != r->cols || w->rows != r->cols ||
        !(alpha >= 0 && alpha <= 1) || r->rows > SIZE_MAX - r->cols)
        return RW_INVALID;
    size_t nodes = r->rows + r->cols;
    if (nodes >= SIZE_MAX / sizeof(size_t) || w->nnz > SIZE_MAX - nodes ||
        r->nnz > (SIZE_MAX - nodes - w->nnz) / 2) return RW_INVALID;
    size_t capacity = nodes + 2 * r->nnz + w->nnz;
    if (capacity > SIZE_MAX / sizeof(double) || capacity > SIZE_MAX / sizeof(size_t))
        return RW_INVALID;

    rw_status status = RW_NOMEM;
    rw_model *m = rw_zero(1, sizeof(*m));
    double *sums = rw_zero(nodes, sizeof(*sums));
    double *degree = rw_zero(r->cols, sizeof(*degree));
    size_t *next = rw_alloc(nodes, sizeof(*next));
    if (!m || !sums || !degree || !next) goto done;
    if (!sum_weights(r, sums, sums + r->rows) || !sum_weights(w, degree, NULL)) {
        status = RW_INVALID;
        goto done;
    }
    m->users = r->rows;
    m->items = r->cols;
    if (!rw_matrix_init(&m->p, nodes, capacity)) goto done;
    build_transition(m, r, w, alpha, sums, sums + r->rows, degree, next);
    if (!rw_matrix_init(&m->pt, nodes, m->p.nnz)) goto done;
    transpose(m, next);
    *out = m;
    status = RW_OK;
done:
    if (status != RW_OK) rw_model_free(m);
    free(next);
    free(sums);
    free(degree);
    return status;
}

rw_status rw_check_batch(size_t nusers, size_t nitems, const size_t *users, size_t count,
                         const size_t *candidates, size_t rows, const double *scores) {
    if ((!candidates && rows != nitems) || (count && !users) ||
        count > SIZE_MAX / sizeof(size_t) || (rows && count > SIZE_MAX / sizeof(double) / rows))
        return RW_INVALID;
    if (rows && count && !scores) return RW_INVALID;
    for (size_t i = 0; i < count; ++i)
        if (users[i] >= nusers) return RW_INVALID;
    if (candidates)
        for (size_t i = 0; i < count * rows; ++i)
            if (candidates[i] >= nitems) return RW_INVALID;
    return RW_OK;
}

rw_status rw_ranking_metrics(const double *scores, size_t items, const size_t *candidates,
                             size_t count, size_t topn, rw_metrics *out) {
    if (!scores || !candidates || !count || !topn || !out || candidates[0] >= items ||
        count > SIZE_MAX / sizeof(size_t)) return RW_INVALID;
    double target = scores[candidates[0]];
    size_t rank = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t j = candidates[i];
        if (j >= items || !isfinite(scores[j])) return RW_INVALID;
        rank += scores[j] >= target;
    }
    *out = (rw_metrics){rank, 0, 0, 0};
    if (rank <= topn) *out = (rw_metrics){rank, 1, 1.0 / rank, 1.0 / log2(rank + 1.0)};
    return RW_OK;
}
