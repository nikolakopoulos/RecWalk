/* Standalone checks against a hand-normalized graph and dense walk powers. */
#include "recwalk.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define CHECK(expr) do {                                                        \
    if (!(expr)) {                                                              \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE);                                                     \
    }                                                                           \
} while (0)
#define OK(call) CHECK((call) == RW_OK)
#define INVALID(call) CHECK((call) == RW_INVALID)

enum { USERS = 3, ITEMS = 3, N = USERS + ITEMS, REQUESTS = 27 };

static void close_to(double actual, double expected) {
    CHECK(fabs(actual - expected) <= 1e-12);
}

/* User 2 is isolated. Item 1 has no interactions but is reachable via W.
 * Inputs go out of scope before the first query. */
static rw_model *fixture(double alpha) {
    size_t rp[] = {0, 1, 2, 4}, ri[] = {0, 2, 0, 1};
    double rv[] = {2, 0, 1, 3};
    size_t wp[] = {0, 2, 3, 4}, wi[] = {1, 2, 0, 2};
    double wv[] = {1, 1, 2, 1};
    rw_csc R = {USERS, ITEMS, 4, rp, ri, rv}, W = {ITEMS, ITEMS, 4, wp, wi, wv};
    rw_model *m;
    OK(rw_fit(&m, &R, &W, alpha));
    CHECK(rw_users(m) == USERS && rw_items(m) == ITEMS);
    return m;
}

/* Compare a full catalog with ordered pairs, including a repeated ID.
 * Repeated user requests span three full eight-lane blocks and a tail. */
static void check_batch(const rw_model *m, const rw_solver *s, size_t k,
                        double expected[USERS][ITEMS]) {
    size_t users[REQUESTS], ids[2 * REQUESTS];
    double full[ITEMS * REQUESTS], pairs[2 * REQUESTS], serial[2 * REQUESTS];
    for (size_t j = 0; j < REQUESTS; ++j) {
        users[j] = (2 * j + 1) % USERS;
        ids[2 * j] = (j / USERS) % ITEMS;
        ids[2 * j + 1] = j % 2 ? ids[2 * j] : (ids[2 * j] + 1) % ITEMS;
    }
    if (s) {
        OK(rw_solve(s, users, REQUESTS, NULL, ITEMS, 5, full));
        OK(rw_solve(s, users, REQUESTS, ids, 2, 4, pairs));
    } else {
        OK(rw_kstep_batch(m, users, REQUESTS, k, NULL, ITEMS, 2, full));
        OK(rw_kstep_batch(m, users, REQUESTS, k, ids, 2, 1, serial));
        OK(rw_kstep_batch(m, users, REQUESTS, k, ids, 2, 3, pairs));
        for (size_t i = 0; i < 2 * REQUESTS; ++i)
            CHECK(pairs[i] == serial[i]);
    }
    for (size_t j = 0; j < REQUESTS; ++j) {
        for (size_t i = 0; i < ITEMS; ++i)
            close_to(full[ITEMS * j + i], expected[users[j]][i]);
        for (size_t i = 2 * j; i < 2 * j + 2; ++i)
            close_to(pairs[i], expected[users[j]][ids[i]]);
    }
}

static void check_graph(double a, double eta) {
    double b = 1 - a;
    const double P[N][N] = {
        {b, 0, 0, 2*a/3, 0, a/3},
        {0, b, 0, 0, 0, a},
        {0, 0, 1, 0, 0, 0},
        {a, 0, 0, 0, b, 0},
        {0, 0, 0, b/2, a + b/2, 0},
        {a/4, 3*a/4, 0, b/2, 0, b/2}
    };
    rw_model *m = fixture(a);
    rw_csc actual = rw_transition(m);
    CHECK(actual.rows == N && actual.cols == N && actual.ptr[N] == actual.nnz);
    for (size_t j = 0; j < N; ++j) {
        size_t p = actual.ptr[j];
        for (size_t i = 0; i < N; ++i) {
            if (P[i][j] == 0)
                continue;
            CHECK(p < actual.ptr[j + 1] && actual.index[p] == i);
            close_to(actual.value[p++], P[i][j]);
        }
        CHECK(p == actual.ptr[j + 1]);
    }

    /* PageRank is a geometric mixture. At eta <= 0.8, the remaining
     * probability mass after 160 terms is at most 0.8^160 < 4e-16. */
    double walks[8][USERS][ITEMS], pr[USERS][ITEMS] = {{0}}, scores[ITEMS];
    for (size_t u = 0; u < USERS; ++u) {
        double x[N] = {0}, weight = 1 - eta;
        x[u] = 1;
        for (size_t k = 0; k < 160; ++k) {
            if (k < 8)
                OK(rw_kstep(m, u, k, scores));
            for (size_t i = 0; i < ITEMS; ++i) {
                pr[u][i] += weight * x[USERS + i];
                if (k < 8) {
                    walks[k][u][i] = x[USERS + i];
                    close_to(scores[i], walks[k][u][i]);
                }
            }
            double y[N] = {0};
            for (size_t i = 0; i < N; ++i)
                for (size_t j = 0; j < N; ++j)
                    y[j] += x[i] * P[i][j];
            for (size_t i = 0; i < N; ++i)
                x[i] = y[i];
            weight *= eta;
        }
        OK(rw_pagerank(m, u, eta, 1e-12, 1000, scores));
        for (size_t i = 0; i < ITEMS; ++i)
            close_to(scores[i], pr[u][i]);
    }
    for (size_t k = 0; k < 8; ++k)
        check_batch(m, NULL, k, walks[k]);
    rw_solver *s;
    OK(rw_solver_create(&s, m, eta));
    rw_model_free(m);
    check_batch(NULL, s, 0, pr);
    rw_solver_free(s);
}

static void check_fit(void) {
    const size_t ptr[] = {0, 1, 2}, indices[] = {0, 1};
    const double vals[] = {DBL_TRUE_MIN, 0};
    rw_csc R = {2, 2, 2, ptr, indices, vals};
    rw_csc W = {2, 2, 0, (size_t[]){0, 0, 0}, NULL, NULL};
    rw_model *m;
    double scores[2];
    OK(rw_fit(&m, &R, &W, 0.5));
    OK(rw_kstep(m, 0, 2, scores));
    CHECK(scores[0] == 0.5 && scores[1] == 0);
    rw_model_free(m);

    /* No incoming interaction edges. Skip the dense solve even with eta > 0. */
    OK(rw_fit(&m, &W, &W, 0.5));
    rw_solver *s;
    size_t user = 0;
    OK(rw_solver_create(&s, m, 0.9));
    OK(rw_solve(s, &user, 1, NULL, 2, 1, scores));
    CHECK(scores[0] == 0 && scores[1] == 0);
    rw_solver_free(s);
    rw_model_free(m);

    max_align_t sentinel;
    m = (void *)&sentinel;
    INVALID(rw_fit(&m, &R, &W, NAN));
    CHECK(!m);
    INVALID(rw_fit(&m, &R, &W, 1.1));
    rw_csc bad = R;
    bad.cols = 1;
    INVALID(rw_fit(&m, &R, &bad, 0.1));
    bad = R;
    bad.ptr = (size_t[]){0, 2, 1};
    INVALID(rw_fit(&m, &bad, &W, 0.1));
    bad.ptr = (size_t[]){0, 2, 2};
    bad.index = (size_t[]){1, 1};
    INVALID(rw_fit(&m, &bad, &W, 0.1));
    bad.index = (size_t[]){0, 2};
    INVALID(rw_fit(&m, &bad, &W, 0.1));
    bad.index = indices;
    bad.value = (double[]){DBL_MAX, DBL_MAX};
    INVALID(rw_fit(&m, &bad, &W, 0.1)); /* Column sum overflow. */
    bad.ptr = ptr;
    bad.index = (size_t[]){0, 0};
    INVALID(rw_fit(&m, &bad, &W, 0.1)); /* Row sum overflow. */
    INVALID(rw_fit(&m, &R, &bad, 0.1));
    bad.value = (double[]){-1, 2};
    INVALID(rw_fit(&m, &R, &bad, 0.1));
    bad.value = (double[]){INFINITY, 2};
    INVALID(rw_fit(&m, &bad, &W, 0.1));
}

static void check_queries(void) {
    rw_model *m = fixture(0.25);
    max_align_t sentinel;
    rw_solver *s = (void *)&sentinel;
    double y[ITEMS];
    size_t u = 0, bad = USERS;
    INVALID(rw_kstep(m, USERS, 0, y));
    INVALID(rw_pagerank(m, 0, 1, 1e-12, 1000, y));
    INVALID(rw_pagerank(m, 0, 0.7, INFINITY, 1000, y));
    INVALID(rw_pagerank(m, 0, 0.7, 1e-12, 0, y));
    CHECK(rw_pagerank(m, 0, 0.7, 1e-12, 1, y) == RW_NO_CONVERGENCE);
    INVALID(rw_solver_create(&s, m, NAN));
    CHECK(!s);
    OK(rw_solver_create(&s, m, 0.7));
    OK(rw_solve(s, NULL, 0, NULL, ITEMS, 1, NULL));
    OK(rw_kstep_batch(m, &u, 1, 2, &u, 0, 1, NULL));
    INVALID(rw_solve(s, &u, 1, NULL, ITEMS, 0, y));
    INVALID(rw_kstep_batch(m, &u, 1, 2, NULL, ITEMS, 0, y));
    INVALID(rw_solve(s, &u, 1, &bad, 1, 1, y));
    INVALID(rw_kstep_batch(m, &bad, 1, 0, NULL, ITEMS, 1, y));
    INVALID(rw_solve(s, &u, 1, NULL, 1, 1, y));
    INVALID(rw_kstep_batch(m, &u, 1, 0, &u, SIZE_MAX, 1, y));
    rw_solver_free(s);
    rw_model_free(m);
}

static void check_metrics(void) {
    const double scores[] = {0.2, 0.8, 0.2, 1, NAN};
    const size_t ids[] = {0, 1, 2, 4, 5};
    rw_metrics r;
    OK(rw_ranking_metrics(scores, 5, ids, 3, 3, &r));
    CHECK(r.rank == 3 && r.hr == 1 && r.ndcg == 0.5);
    close_to(r.rr, 1.0 / 3);
    OK(rw_ranking_metrics(scores, 5, ids, 3, 2, &r));
    CHECK(r.rank == 3 && r.hr == 0 && r.rr == 0 && r.ndcg == 0);
    INVALID(rw_ranking_metrics(scores, 5, ids, 0, 3, &r));
    INVALID(rw_ranking_metrics(scores, 5, ids, 4, 3, &r));
    INVALID(rw_ranking_metrics(scores, 5, ids + 4, 1, 3, &r));
}

static void check_reader(void) {
    const char *cases[] = {"2 0.1 4 0.25 2 0.4\n\n 1 1\t1 0.5", "", "1", "0 1", "5 1",
                           "a 1", "1 -1", "1 inf", "1 nan", "\n\n\n\n1 1", "1 1e308 1 1e308",
                           "1 1e-400", "1 -1e-400"};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char path[] = "/tmp/recwalk-model-XXXXXX";
        int fd = mkstemp(path);
        CHECK(fd >= 0);
        FILE *f = fdopen(fd, "w");
        CHECK(f && fputs(cases[i], f) >= 0 && fclose(f) == 0);
        max_align_t sentinel;
        rw_item_model *w = (void *)&sentinel;
        rw_status status = rw_read_item_model(&w, path, 4);
        CHECK(unlink(path) == 0);
        if (i >= 2) {
            CHECK(status == RW_INVALID && !w);
            continue;
        }
        CHECK(status == RW_OK);
        rw_csc A = rw_item_view(w);
        CHECK(A.rows == 4 && A.cols == 4 && A.nnz == (i == 0 ? 3 : 0));
        if (i == 0) {
            CHECK(A.ptr[0] == 0 && A.ptr[1] == 1 && A.ptr[2] == 2 && A.ptr[3] == 2 && A.ptr[4] == 3);
            CHECK(A.index[0] == 2 && A.index[1] == 0 && A.index[2] == 0);
            CHECK(A.value[0] == 1.5 && A.value[1] == 0.5 && A.value[2] == 0.25);
        }
        rw_item_model_free(w);
    }
}

int main(void) {
    check_graph(0.0, 0.7);
    check_graph(0.35, 0.8);
    check_graph(1.0, 0.7);
    check_graph(0.35, 0.0);
    check_fit();
    check_queries();
    check_metrics();
    check_reader();
    puts("RecWalk C API checks passed.");
    return 0;
}
