"""Feature-major bit-packed matching for flat Tensor clause banks."""

from tmu.clause_bank.clause_bank_cuda import load_cuda_kernel


class FeatureMajorMatcher:
    def __init__(self):
        self.module = load_cuda_kernel([], "cuda/tensor_feature_major.cu")
        self.pack = self.module.get_function("tc_feature_pack")
        self.pack.prepare("PPiii")
        self.match = self.module.get_function("tc_feature_match")
        self.match.prepare("PPPPiiiii")
        self.scores = self.module.get_function("tc_feature_scores")
        self.scores.prepare("PPPPiiiii")

    def workspace(self, allocate, rows, slots, clauses, chunks):
        tiles = (rows + 31) // 32
        return (allocate("feature_major_input", chunks * 32 * tiles * 4),
                allocate("feature_major_hits", slots * clauses * tiles * 4))

    def launch(self, bank, workspace, x, masks, counts, weights, fired, scores,
               rows, slots, reject_empty, write_fired, stream=None, pack_input=True):
        clauses = int(bank.number_of_clauses)
        chunks = int(bank.number_of_ta_chunks)
        tiles = (rows + 31) // 32
        tile_blocks = (tiles + 63) // 64
        features, hits = workspace
        calls = (
            ("feature_pack", self.pack, (tiles * ((chunks + 15) // 16), 1, 1), (128, 1, 1),
             (x, features, rows, chunks, tiles)),
            ("feature_match", self.match, (slots * clauses * tile_blocks, 1, 1), (64, 1, 1),
             (features, masks, counts, hits, rows, chunks, tiles, tile_blocks, int(reject_empty))),
            ("feature_scores", self.scores, ((rows * slots + 127) // 128, 1, 1), (128, 1, 1),
             (hits, weights, fired, scores, rows, clauses, slots, tiles, int(write_fired))),
        )
        for name, kernel, grid, block, args in calls if pack_input else calls[1:]:
            if stream is None:
                bank._time_call(name, kernel.prepared_call, grid, block, *args)
            else:
                kernel.prepared_async_call(grid, block, stream, *args)
