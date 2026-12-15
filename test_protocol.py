"""Network-free boundary, ranking and causality tests on synthetic data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tgb.nodeproppred.evaluate import Evaluator

from evaluate import score
from genre_data import batch_ends, read_events
from memory import Memory, ideal_dcg
from ranker import DIM, K, PURGE, Ranker, training_data
from streams import G, Simple

torch.set_num_threads(1)


def play(memory, genres=(0, 1, 2), user=0):
    idx = np.asarray(genres, dtype=np.int32) + user * G
    memory.update(idx, np.ones(len(idx)), np.ones(len(idx), dtype=np.int64))


class Protocol(unittest.TestCase):
    def test_tie_crossing_tenth_position(self):
        y = np.eye(12)[[9]]
        p = np.array([[2] * 9 + [1] * 3])
        self.assertAlmostEqual(
            score(Evaluator("tgbn-genre"), y, p), 1 / np.log2(11) / 3
        )

    def test_idcg_uses_only_ten_values(self):
        y = np.ones((2, G))
        expected = np.sum(1 / np.log2(np.arange(2, 12)))
        np.testing.assert_allclose(ideal_dcg(y), expected)

    def test_partial_loader_batch(self):
        np.testing.assert_array_equal(batch_ends(np.arange(403)), [199, 399, 402])

    def test_boundary_and_disordered_events(self):
        # The additional edge at t=10 must not enter the query at t=10.
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "tiny.def"
            import zlib

            blob = b"ts,user_id,genre,weight\r\n"
            blob += b"".join(f"1000000009,u,g{j},1\r\n".encode() for j in range(G))
            blob += b"1000000010,u,g0,3\r\n1000000008,u,g0,2\r\n1000000020,u,g0,9\r\n"
            source.write_bytes(
                b"PK\x03\x04"
                + bytes(4)
                + b"\x08\x00"
                + bytes(20)
                + zlib.compress(blob, wbits=-15)
            )
            _, _, events = read_events(
                source, root / "rows.csv", np.array([1000000010, 1000000020]), G + 3
            )
            np.testing.assert_array_equal(events["ep"], [0, G, G + 1])
            np.testing.assert_array_equal(events["ew"][[0, G]], [3, 3])
            np.testing.assert_array_equal(events["ec"][[0, G]], [2, 1])

    def test_rolling_memory_and_empty_day(self):
        model = Memory()
        play(model, (0,))
        for _ in range(7):
            play(model, ())
        self.assertAlmostEqual(model.history["b7"][0, 0], 0.5 / np.sqrt(2))
        self.assertAlmostEqual(model.active_short[0, 0], 1 / np.sqrt(2))

    def test_cold_start_and_simple_reference(self):
        simple, rich = Simple(), Memory()
        for m in (simple, rich):
            play(m, (0, 13, 21))
            play(m, (1, 12), 1)
        ids = np.array([0, 1, 2])
        _, base, pop = rich.shortlist(ids, K)
        np.testing.assert_allclose(base, simple.predict(ids))
        np.testing.assert_allclose(base[2], 0.03 * pop[0])
        x, _, _ = rich.features(ids, K)
        self.assertEqual(x.shape, (3, K, DIM))
        self.assertTrue(np.isfinite(x).all())

    def test_neighbor_excludes_self(self):
        model = Memory()
        play(model)
        self.assertEqual(model.similarities(np.array([0])).sum(), 0)
        play(model, user=1)
        similarity = model.similarities(np.array([0]))
        self.assertEqual(similarity[0, 0], 0)
        self.assertGreater(similarity[0, 1], 0)

    def test_query_membership_does_not_change_prediction_features(self):
        memory = Memory()
        play(memory)
        play(memory, (1, 12), 1)
        alone, _, c = memory.features(np.array([0]), K)
        together, _, cs = memory.features(np.array([1, 0]), K)
        np.testing.assert_array_equal(c[0], cs[1])
        np.testing.assert_allclose(alone[0], together[1], rtol=1e-5, atol=1e-7)

    def test_candidate_permutation(self):
        torch.manual_seed(42)
        ranker = Ranker().eval()
        x = torch.randn(3, K, DIM)
        order = torch.randperm(K)
        torch.testing.assert_close(ranker(x)[:, order], ranker(x[:, order]))

    def test_fit_cannot_use_validation_or_test(self):
        class Guarded:
            split = np.repeat([0, 1, 2], [42, 2, 2])

            def events(self, d):
                if d >= 42:
                    raise AssertionError("future event")
                return np.arange(2), np.ones(2), np.ones(2)

            def query(self, d):
                if d >= 42 - PURGE:
                    raise AssertionError("future query")
                return np.array([0])

            def target(self, d):
                if d >= 42 - PURGE:
                    raise AssertionError("future target")
                return np.eye(1, G)

        tensors, _, memory = training_data(Guarded())
        self.assertEqual(memory.day, 41)
        self.assertEqual(len(tensors[0]), 2)
        for tensor in tensors:
            self.assertTrue(torch.isfinite(tensor).all())


if __name__ == "__main__":
    unittest.main()
