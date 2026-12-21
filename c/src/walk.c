#include "internal.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <string.h>

/* The only source at step zero is the user. Scatter its outgoing edges,
 * then those of its neighbors, into one lane of a zeroed buffer. The
 * sorted neighbors give the same summation order as a column of P. */
static void start(const rw_matrix *pt, size_t user, size_t k, double *x, size_t stride) {
    for (size_t p = pt->ptr[user]; p < pt->ptr[user + 1]; ++p) {
        size_t j = pt->index[p];
        double weight = pt->value[p];
        if (k == 1) {
            x[stride * j] = weight;
        } else {
            for (size_t q = pt->ptr[j]; q < pt->ptr[j + 1]; ++q)
                x[stride * pt->index[q]] += weight * pt->value[q];
        }
    }
}

static double dot(const rw_matrix *p, size_t j, const double *x, size_t stride) {
    double score = 0;
    for (size_t t = p->ptr[j]; t < p->ptr[j + 1]; ++t)
        score += x[stride * p->index[t]] * p->value[t];
    return score;
}

rw_status rw_kstep(const rw_model *model, size_t user, size_t k, double *scores) {
    if (!model || user >= model->users || !scores)
        return RW_INVALID;
    if (!k) {
        memset(scores, 0, model->items * sizeof(double));
        return RW_OK;
    }

    size_t n = model->users + model->items;
    double *storage = rw_alloc(n, (k > 3 ? 2 : 1) * sizeof(double));
    if (!storage)
        return RW_NOMEM;
    double *x = storage, *y = storage + n;
    memset(x, 0, n * sizeof(double));
    start(&model->pt, user, k, x, 1);
    for (size_t step = 3; step < k; ++step) {
        for (size_t j = 0; j < n; ++j)
            y[j] = dot(&model->p, j, x, 1);
        double *tmp = x;
        x = y;
        y = tmp;
    }
    if (k <= 2)
        memcpy(scores, x + model->users, model->items * sizeof(double));
    else
        for (size_t i = 0; i < model->items; ++i)
            scores[i] = dot(&model->p, model->users + i, x, 1);
    free(storage);
    return RW_OK;
}

rw_status rw_pagerank(const rw_model *model, size_t user, double eta,
                      double tol, size_t maxiter, double *scores) {
    if (!model || user >= model->users || !scores || !(eta >= 0 && eta < 1) ||
        !isfinite(tol) || tol <= 0 || !maxiter)
        return RW_INVALID;
    if (eta == 0) {
        memset(scores, 0, model->items * sizeof(double));
        return RW_OK;
    }

    size_t n = model->users + model->items;
    double *storage = rw_alloc(n, 2 * sizeof(double));
    if (!storage)
        return RW_NOMEM;
    double *x = storage, *y = storage + n;
    memset(x, 0, n * sizeof(double));
    x[user] = 1;
    rw_status status = RW_NO_CONVERGENCE;
    for (size_t step = 0; step < maxiter; ++step) {
        double delta = 0;
        for (size_t j = 0; j < n; ++j) {
            y[j] = eta * dot(&model->p, j, x, 1);
            if (j == user)
                y[j] += 1 - eta;
            delta += fabs(y[j] - x[j]);
        }
        /* The contraction bound includes both the user and item blocks. */
        if (delta <= tol * (1 - eta)) {
            memcpy(scores, y + model->users, model->items * sizeof(double));
            status = RW_OK;
            break;
        }
        double *tmp = x;
        x = y;
        y = tmp;
    }
    free(storage);
    return status;
}

enum { LANES = 8 };

/* Independent queries share the edge stream. Keep additions within each
 * query in source order while the compiler vectorizes across the lanes. */
static void gather(const rw_matrix *p, size_t j, const double *x, double *dest) {
    double sums[LANES] = {0};
    for (size_t t = p->ptr[j]; t < p->ptr[j + 1]; ++t) {
        const double *row = x + LANES * p->index[t];
        for (size_t l = 0; l < LANES; ++l)
            sums[l] += row[l] * p->value[t];
    }
    memcpy(dest, sums, sizeof(sums));
}

typedef struct {
    const rw_model *model;
    const size_t *users, *candidates;
    size_t count, rows, k, blocks, workers;
    double *scores;
} batch;

/* Only the final step can omit destinations. Candidate lists can differ
 * across lanes, so compute a separate dot product for each requested item. */
static void finish(const batch *b, const double *x, size_t first, size_t width) {
    const rw_model *model = b->model;
    double *out = b->scores + first * b->rows;
    if (b->candidates || b->k <= 2) {
        for (size_t l = 0; l < width; ++l) {
            for (size_t i = 0; i < b->rows; ++i) {
                size_t item = b->candidates ? b->candidates[(first + l) * b->rows + i] : i;
                size_t j = model->users + item;
                out[l * b->rows + i] = b->k <= 2 ? x[LANES * j + l]
                                                   : dot(&model->p, j, x + l, LANES);
            }
        }
    } else {
        for (size_t i = 0; i < b->rows; ++i) {
            double sums[LANES];
            gather(&model->p, model->users + i, x, sums);
            for (size_t l = 0; l < width; ++l)
                out[l * b->rows + i] = sums[l];
        }
    }
}

static rw_status walk_blocks(const batch *b, size_t id) {
    const rw_model *model = b->model;
    size_t n = model->users + model->items;
    double *storage = rw_alloc(n, (b->k > 3 ? 2 : 1) * LANES * sizeof(double));
    if (!storage)
        return RW_NOMEM;
    double *x = storage, *y = storage + n * LANES;
    for (size_t block = id; block < b->blocks; block += b->workers) {
        size_t first = block * LANES;
        size_t width = b->count - first < LANES ? b->count - first : LANES;
        memset(x, 0, n * LANES * sizeof(double));
        for (size_t l = 0; l < width; ++l)
            start(&model->pt, b->users[first + l], b->k, x + l, LANES);
        for (size_t step = 3; step < b->k; ++step) {
            for (size_t j = 0; j < n; ++j)
                gather(&model->p, j, x, y + LANES * j);
            double *tmp = x;
            x = y;
            y = tmp;
        }
        finish(b, x, first, width);
    }
    free(storage);
    return RW_OK;
}

typedef struct {
    const batch *request;
    size_t id;
    pthread_t thread;
    rw_status result;
    atomic_int done;
} worker;

static void *run_worker(void *arg) {
    worker *w = arg;
    w->result = walk_blocks(w->request, w->id);
    atomic_store(&w->done, 1);
    return NULL;
}

rw_status rw_kstep_batch(const rw_model *model, const size_t *users, size_t count,
                         size_t k, const size_t *candidates, size_t rows,
                         size_t workers, double *scores) {
    if (!model || !workers)
        return RW_INVALID;
    rw_status status = rw_check_batch(model->users, model->items, users, count,
                                      candidates, rows, scores);
    if (status != RW_OK || !count || !rows)
        return status;
    if (!k) {
        memset(scores, 0, rows * count * sizeof(double));
        return RW_OK;
    }

    size_t blocks = 1 + (count - 1) / LANES;
    if (workers > blocks)
        workers = blocks;
    const batch request = {model, users, candidates, count, rows, k, blocks, workers, scores};
    if (workers == 1)
        return walk_blocks(&request, 0);

    /* The calling thread handles block group zero. All workers have
     * private buffers and write disjoint columns of the caller's output. */
    worker *pool = rw_alloc(workers - 1, sizeof(*pool));
    if (!pool)
        return RW_NOMEM;
    size_t started = 0;
    for (; started < workers - 1; ++started) {
        worker *w = pool + started;
        w->request = &request;
        w->id = started + 1;
        atomic_init(&w->done, 0);
        if (pthread_create(&w->thread, NULL, run_worker, w)) {
            status = RW_THREAD;
            break;
        }
    }
    if (status == RW_OK)
        status = walk_blocks(&request, 0);
    for (size_t i = 0; i < started; ++i) {
        worker *w = pool + i;
        if (pthread_join(w->thread, NULL)) {
            /* Even on join failure the caller must be free to release
             * the model, inputs and outputs as soon as we return. */
            while (!atomic_load(&w->done))
                sched_yield();
            pthread_detach(w->thread);
            status = RW_THREAD;
        } else if (status == RW_OK) {
            status = w->result;
        }
    }
    free(pool);
    return status;
}
