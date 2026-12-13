/* Per-clause specificity wrappers; shared packed-state implementation. */
extern "C" {
__global__ void tc_feedback_multigranular(
    const unsigned long long *ta_ptrs,
    int *weights,
    const unsigned int *X,
    const unsigned char *fired_all,
    const int *sums,
    const int *targets,
    const int *not_targets,
    const int *clause_active,
    const unsigned int *literal_active,
    int *counts,
    int n,
    int n_clauses,
    int n_slots,
    int chunks,
    int bits,
    int T,
    float inv_s,
    int boost,
    int max_included,
    int weighted,
    float type_i_p,
    float type_ii_p,
    int do_type_i,
    int do_type_ii,
    int confidence_driven,
    unsigned int filter,
    unsigned int seed,
    unsigned int *masks,
    int *match_counts,
    int class0,
    int class1, const float *clause_inv_s) {
    tc_feedback_impl(ta_ptrs, weights, X, fired_all, sums, targets, not_targets, clause_active, literal_active, counts, n, n_clauses, n_slots, chunks, bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p, do_type_i, do_type_ii, confidence_driven, filter, seed, masks, match_counts, class0, class1, nullptr, nullptr, 0, nullptr, 1, clause_inv_s);
}
__global__ void tc_feedback_conv_multigranular(
    const unsigned long long *ta_ptrs, int *weights, const unsigned *X,
    const unsigned char *fired_all, const int *sums, const int *targets,
    const int *not_targets, const int *clause_active,
    const unsigned *literal_active, int *counts,
    int n, int n_clauses, int n_slots, int chunks, int bits, int T,
    float inv_s, int boost, int max_included, int weighted,
    float type_i_p, float type_ii_p, int do_type_i, int do_type_ii,
    int confidence_driven, unsigned filter, unsigned seed,
    unsigned *masks, int *match_counts, int class0, int class1,
    const int *patch_index, int patches, const float *clause_inv_s)
{
    tc_feedback_impl(ta_ptrs, weights, X, fired_all, sums, targets, not_targets,
        clause_active, literal_active, counts, n, n_clauses, n_slots, chunks,
        bits, T, inv_s, boost, max_included, weighted, type_i_p, type_ii_p,
        do_type_i, do_type_ii, confidence_driven, filter, seed, masks,
        match_counts, class0, class1, nullptr, nullptr, 0, patch_index, patches, clause_inv_s);
}
}
