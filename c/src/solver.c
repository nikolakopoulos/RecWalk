#include "internal.h"

#include <limits.h>
#include <string.h>

/* Accelerate supplies a C interface. The Fortran ABI used by OpenBLAS
 * and Julia's ILP64 libblastrampoline takes a trailing character length. */
#if defined(__APPLE__) && !defined(RW_LAPACK64)
#include <Accelerate/Accelerate.h>
typedef __LAPACK_int rw_lapack_int;
#define RW_LAPACK_MAX INT_MAX
#else
#ifdef RW_LAPACK64
typedef int64_t rw_lapack_int;
#define RW_LAPACK_MAX INT64_MAX
#define dgetrf_ dgetrf_64_
#define dgetrs_ dgetrs_64_
#else
typedef int rw_lapack_int;
#define RW_LAPACK_MAX INT_MAX
#endif
extern void dgetrf_(const rw_lapack_int *, const rw_lapack_int *, double *,
                    const rw_lapack_int *, rw_lapack_int *, rw_lapack_int *);
extern void dgetrs_(const char *, const rw_lapack_int *, const rw_lapack_int *,
                    const double *, const rw_lapack_int *, const rw_lapack_int *,
                    double *, const rw_lapack_int *, rw_lapack_int *, size_t);
#endif

struct rw_solver {
    size_t users, items;
    rw_matrix rhs;
    double *lu;
    rw_lapack_int *pivots;
};

void rw_solver_free(rw_solver *solver) {
    if (!solver)
        return;
    rw_matrix_free(&solver->rhs);
    free(solver->lu);
    free(solver->pivots);
    free(solver);
}

/* In a user column of either orientation, only a self-loop can precede
 * the item entries. At alpha = 1 that diagonal may be absent. */
static size_t first_item(const rw_matrix *a, size_t u) {
    size_t start = a->ptr[u];
    return start + (start < a->ptr[u + 1] && a->index[start] == u);
}

static rw_status factor(rw_solver *solver, const rw_model *model, double eta) {
    const size_t n = model->users, m = model->items;
    const rw_matrix *p = &model->p, *pt = &model->pt;
    rw_matrix *rhs = &solver->rhs;
    size_t edges = 0;
    for (size_t u = 0; u < n; ++u)
        edges += pt->ptr[u + 1] - first_item(pt, u);
    if (!edges)
        return RW_OK;
    if (m > RW_LAPACK_MAX || m > SIZE_MAX / sizeof(double) / m)
        return RW_INVALID;

    if (!rw_matrix_init(rhs, n, edges))
        return RW_NOMEM;
    rhs->nnz = edges;
    solver->pivots = rw_alloc(m, sizeof(rw_lapack_int));
    solver->lu = rw_zero(m * m, sizeof(double));
    if (!solver->pivots || !solver->lu)
        return RW_NOMEM;

    /* Eliminate the diagonal user block. For B = (I - eta Puu)^-1 eta Pui,
     * store (1 - eta) B' by user and accumulate Piu B directly into the
     * column-major factor buffer as a sum of sparse outer products. */
    size_t t = 0;
    for (size_t u = 0; u < n; ++u) {
        const size_t from = first_item(p, u);
        const double diag = from == p->ptr[u] ? 0.0 : p->value[p->ptr[u]];
        const double scale = eta / (1.0 - eta * diag);
        rhs->ptr[u] = t;
        for (size_t q = first_item(pt, u); q < pt->ptr[u + 1]; ++q) {
            const size_t j = pt->index[q] - n;
            const double b = scale * pt->value[q];
            rhs->index[t] = j;
            rhs->value[t++] = (1.0 - eta) * b;
            double *column = solver->lu + j * m;
            for (size_t r = from; r < p->ptr[u + 1]; ++r)
                column[p->index[r] - n] += p->value[r] * b;
        }
    }
    rhs->ptr[n] = t;

    /* S = I - eta (Pii + Piu B). Each request solves S' x = rhs[:,u]. */
    for (size_t j = 0; j < m; ++j) {
        double *column = solver->lu + j * m;
        for (size_t r = p->ptr[n + j]; r < p->ptr[n + j + 1]; ++r)
            if (p->index[r] >= n)
                column[p->index[r] - n] += p->value[r];
        for (size_t i = 0; i < m; ++i)
            column[i] *= -eta;
        column[j] += 1.0;
    }
    rw_lapack_int size = (rw_lapack_int)m, info;
    dgetrf_(&size, &size, solver->lu, &size, solver->pivots, &info);
    return info == 0 ? RW_OK : RW_LAPACK;
}

rw_status rw_solver_create(rw_solver **out, const rw_model *model, double eta) {
    if (!out)
        return RW_INVALID;
    *out = NULL;
    if (!model || !(eta >= 0.0 && eta < 1.0))
        return RW_INVALID;
    rw_solver *solver = rw_zero(1, sizeof(*solver));
    if (!solver)
        return RW_NOMEM;
    solver->users = model->users;
    solver->items = model->items;
    rw_status status = eta == 0.0 ? RW_OK : factor(solver, model, eta);
    if (status != RW_OK) {
        rw_solver_free(solver);
        return status;
    }
    *out = solver;
    return RW_OK;
}

rw_status rw_solve(const rw_solver *solver, const size_t *users, size_t count,
                   const size_t *candidates, size_t rows, size_t blocksize, double *scores) {
    if (!solver || !blocksize)
        return RW_INVALID;
    const size_t m = solver->items;
    rw_status status = rw_check_batch(solver->users, m, users, count, candidates, rows, scores);
    if (status != RW_OK || !rows || !count)
        return status;
    if (!solver->lu) {
        memset(scores, 0, rows * count * sizeof(*scores));
        return RW_OK;
    }

    /* Solve full-catalog requests in place. Candidate queries have a private
     * scratch block so independent callers can share read-only factors. */
    size_t width = blocksize < count ? blocksize : count;
    if (width > RW_LAPACK_MAX)
        width = RW_LAPACK_MAX;
    if (width > SIZE_MAX / sizeof(double) / m)
        return RW_INVALID;
    double *buffer = candidates ? rw_alloc(width * m, sizeof(double)) : NULL;
    if (candidates && !buffer)
        return RW_NOMEM;
    const rw_matrix *rhs = &solver->rhs;
    for (size_t start = 0; start < count;) {
        const size_t cols = count - start < width ? count - start : width;
        double *block = candidates ? buffer : scores + start * m;
        memset(block, 0, cols * m * sizeof(*block));
        for (size_t j = 0; j < cols; ++j) {
            size_t u = users[start + j];
            for (size_t t = rhs->ptr[u]; t < rhs->ptr[u + 1]; ++t)
                block[j * m + rhs->index[t]] = rhs->value[t];
        }
        rw_lapack_int size = (rw_lapack_int)m, nrhs = (rw_lapack_int)cols, info;
#if defined(__APPLE__) && !defined(RW_LAPACK64)
        dgetrs_("T", &size, &nrhs, solver->lu, &size, solver->pivots, block, &size, &info);
#else
        dgetrs_("T", &size, &nrhs, solver->lu, &size, solver->pivots, block, &size, &info, 1);
#endif
        if (info != 0) {
            status = RW_LAPACK;
            break;
        }
        if (candidates) {
            for (size_t j = 0; j < cols; ++j) {
                const size_t offset = (start + j) * rows;
                for (size_t i = 0; i < rows; ++i)
                    scores[offset + i] = block[j * m + candidates[offset + i]];
            }
        }
        start += cols;
    }
    free(buffer);
    return status;
}
