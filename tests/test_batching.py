"""Regression tests for length-aware ONNX batch preparation."""

from __future__ import annotations

import unittest

import numpy as np

from ojinjinnet.infer import _bucket_batches, _encode_batch


class BatchPreparationTest(unittest.TestCase):
    def test_bucket_batches_are_longest_first_and_compact(self) -> None:
        seqs = [
            [1] * 10,  # 0: <=32 bucket
            [1] * 120,  # 1: <=128 bucket
            [1] * 20,  # 2: <=32 bucket
            [1] * 60,  # 3: <=64 bucket
            [1] * 31,  # 4: <=32 bucket
        ]
        jobs = _bucket_batches(seqs, max_len=192, batch_size=2)
        self.assertEqual([idxs for idxs, _ in jobs], [[1], [3], [4, 2], [0]])
        self.assertEqual([len(job_seqs[0]) for _, job_seqs in jobs], [120, 60, 31, 10])


    def test_parallel_batches_use_token_budget(self) -> None:
        seqs = [[1] * 30 for _ in range(40)] + [[1] * 120 for _ in range(20)]
        jobs = _bucket_batches(seqs, max_len=192, batch_size=32, parallel=True)
        short_jobs = [idxs for idxs, job_seqs in jobs if len(job_seqs[0]) == 30]
        long_jobs = [idxs for idxs, job_seqs in jobs if len(job_seqs[0]) == 120]
        self.assertEqual([len(x) for x in short_jobs], [32, 8])
        self.assertEqual([len(x) for x in long_jobs], [8, 8, 4])

    def test_encode_batch_rectangular_fast_path(self) -> None:
        ids, mask = _encode_batch([[5, 6, 7], [8, 9, 10]], pad_id=0)
        np.testing.assert_array_equal(ids, np.asarray([[5, 6, 7], [8, 9, 10]], dtype=np.int64))
        np.testing.assert_array_equal(mask, np.ones((2, 3), dtype=np.int64))

    def test_encode_batch_ragged_padding(self) -> None:
        ids, mask = _encode_batch([[5, 6, 7], [8]], pad_id=99)
        np.testing.assert_array_equal(ids, np.asarray([[5, 6, 7], [8, 99, 99]], dtype=np.int64))
        np.testing.assert_array_equal(mask, np.asarray([[1, 1, 1], [1, 0, 0]], dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
