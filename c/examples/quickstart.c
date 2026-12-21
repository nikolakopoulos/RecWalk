#include <recwalk.h>
#include <stdio.h>

int main(void) {
    /* User 0 knows item 0 and user 1 knows item 1. The item graph is
     * a directed cycle. Sparse columns store source IDs in ascending order. */
    const size_t rp[] = {0, 1, 2, 2}, ri[] = {0, 1};
    const size_t wp[] = {0, 1, 2, 3}, wi[] = {2, 0, 1};
    const double weights[] = {1, 1, 1};
    const rw_csc r = {2, 3, 2, rp, ri, weights}, w = {3, 3, 3, wp, wi, weights};
    const size_t unseen[] = {1, 2};
    double scores[3];
    rw_metrics metrics;
    rw_model *model = NULL;
    rw_status status = rw_fit(&model, &r, &w, 0.2);
    if (status == RW_OK) status = rw_kstep(model, 0, 2, scores);
    if (status == RW_OK) status = rw_ranking_metrics(scores, 3, unseen, 2, 1, &metrics);
    rw_model_free(model);
    if (status != RW_OK) {
        fprintf(stderr, "%s\n", rw_strerror(status));
        return 1;
    }
    printf("Unseen scores: %.2f, %.2f\nRank of target: %zu\n", scores[1], scores[2], metrics.rank);
    return 0;
}
