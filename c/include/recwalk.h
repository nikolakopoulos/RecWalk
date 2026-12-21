#ifndef RECWALK_H
#define RECWALK_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RW_OK = 0,
    RW_INVALID,
    RW_NOMEM,
    RW_NO_CONVERGENCE,
    RW_LAPACK,
    RW_IO,
    RW_THREAD
} rw_status;

typedef struct rw_model rw_model;
typedef struct rw_solver rw_solver;
typedef struct rw_item_model rw_item_model;

/* Zero-based compressed sparse columns. ptr has cols+1 entries, ptr[0]=0
 * and ptr[cols]=nnz. index and value each have nnz entries. Within a
 * column row IDs must strictly increase. Explicit zeros are allowed. */
typedef struct {
    size_t rows, cols, nnz;
    const size_t *ptr, *index;
    const double *value;
} rw_csc;

typedef struct {
    size_t rank;
    double hr, rr, ndcg;
} rw_metrics;

const char *rw_strerror(rw_status status);

/* All constructors clear *out on failure. Destructors accept NULL.
 * The model owns its storage and may outlive R and W. Borrowed views
 * returned by rw_transition and rw_item_view live as long as their owner. */
rw_status rw_fit(rw_model **out, const rw_csc *R, const rw_csc *W, double alpha);
void rw_model_free(rw_model *model);
size_t rw_users(const rw_model *model);
size_t rw_items(const rw_model *model);
rw_csc rw_transition(const rw_model *model);

/* One row per line, pairs of one-based column IDs and weights.
 * Duplicate pairs sum, trailing empty rows may be omitted. */
rw_status rw_read_item_model(rw_item_model **out, const char *path, size_t items);
rw_csc rw_item_view(const rw_item_model *model);
void rw_item_model_free(rw_item_model *model);

/* All user and item IDs in memory start at zero. Scalar outputs hold
 * rw_items(model) doubles. All outputs are caller-owned, disjoint from
 * inputs and valid only on success. */
rw_status rw_kstep(const rw_model *model, size_t user, size_t k, double *scores);
rw_status rw_pagerank(const rw_model *model, size_t user, double eta,
                      double tol, size_t maxiter, double *scores);

/* Batch arrays are column-major with count columns, one per user request.
 * When candidates is NULL, rows must equal the catalog size. Otherwise
 * candidates and scores both have rows*count entries. Repetitions are
 * preserved. Empty batches are allowed. workers and blocksize must be positive. */
rw_status rw_kstep_batch(const rw_model *model, const size_t *users, size_t count,
                         size_t k, const size_t *candidates, size_t rows,
                         size_t workers, double *scores);

/* Factor the dense item system once for a fixed eta. The returned
 * solver owns its factors and can be used after freeing the model. */
rw_status rw_solver_create(rw_solver **out, const rw_model *model, double eta);
void rw_solver_free(rw_solver *solver);
rw_status rw_solve(const rw_solver *solver, const size_t *users, size_t count,
                   const size_t *candidates, size_t rows, size_t blocksize, double *scores);

/* The first candidate is the target. Ties count ahead of it. */
rw_status rw_ranking_metrics(const double *scores, size_t items, const size_t *candidates,
                             size_t count, size_t topn, rw_metrics *out);

#ifdef __cplusplus
}
#endif
#endif
