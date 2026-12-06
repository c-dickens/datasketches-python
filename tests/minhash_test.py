# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import unittest

from datasketches import minhash_sketch, minhash_lsh_index

# These tests check the bindings, not the estimator. The C++ tests of
# datasketches-cpp check the statistics of the sketch and the index.

EMPTY_MARKER = 2**63 - 1
VECTOR_SEED = 9001  # the seed of the test vectors in minhash/SPEC.md


def make_sketch(items, k=128, seed=VECTOR_SEED):
    sk = minhash_sketch(k, seed)
    for item in items:
        sk.update(item)
    return sk


class MinHashSketchTest(unittest.TestCase):
    def test_defaults(self):
        sk = minhash_sketch()
        self.assertEqual(sk.get_num_hashes(), 256)
        self.assertTrue(sk.is_empty())
        self.assertEqual(sk.get_signature(), [EMPTY_MARKER] * 256)
        self.assertEqual(sk.get_serialized_size_bytes(), 8)
        self.assertIn("MinHash sketch summary", str(sk))

    def test_k_zero_raises(self):
        with self.assertRaises(ValueError):
            minhash_sketch(0)
        # k is a uint16: nanobind rejects other values before the C++ check
        self.assertEqual(minhash_sketch(65535).get_num_hashes(), 65535)
        for bad in [65536, -1]:
            with self.assertRaises(TypeError):
                minhash_sketch(bad)

    def test_each_item_type_updates(self):
        items = [1, -1, 2**63, 1.5, "a", "naïve", b"\x00\x01"]
        for item in items:
            sk = minhash_sketch(8, VECTOR_SEED)
            sk.update(item)
            self.assertFalse(sk.is_empty(), repr(item))
            self.assertNotEqual(sk.get_signature(), [EMPTY_MARKER] * 8, repr(item))

    def test_signature_matches_spec_row(self):
        # minhash/SPEC.md, "Test vectors": int64 0, k = 8, seed = 9001
        expected = [0x63994435A96EBAE5, 0x3B617E1A355C0F92, 0x47FB59AD21DC0D5C, 0x681DBA163E1F7EED,
                    0x01AD99477E4DC78D, 0x07EFEC7F1A4C5232, 0x4C3C0D0CED1E2E37, 0x6F31AD0D99A092A9]
        self.assertEqual(make_sketch([0], k=8).get_signature(), expected)
        # minhash/SPEC.md, "Test vectors": string "naïve" (UTF-8)
        expected = [0x2BAB49E4316B5E82, 0x08BAF3D8DEBAD5B2, 0x442F11B08137763A, 0x22A11B18E0B461DB,
                    0x7FD760A870286500, 0x4C58E56854994DE5, 0x309B3D148DF76EFA, 0x6A49322A9722B549]
        self.assertEqual(make_sketch(["naïve"], k=8).get_signature(), expected)
        # the same string as raw UTF-8 bytes gives the same signature (rules 4 and 5)
        self.assertEqual(make_sketch(["naïve".encode("utf-8")], k=8).get_signature(), expected)

    def test_int_and_float_items(self):
        # SPEC.md rule 3: update(1.0) and update(1) are different items,
        # and update(0.0) and update(0) are the same item
        self.assertNotEqual(make_sketch([1]).get_signature(), make_sketch([1.0]).get_signature())
        self.assertEqual(make_sketch([0]).get_signature(), make_sketch([0.0]).get_signature())
        self.assertEqual(make_sketch([0]).get_signature(), make_sketch([-0.0]).get_signature())

    def test_bool_is_int(self):
        self.assertEqual(make_sketch([True]).get_signature(), make_sketch([1]).get_signature())
        self.assertEqual(make_sketch([False]).get_signature(), make_sketch([0]).get_signature())

    def test_unsigned_64_bit_int(self):
        # SPEC.md rule 1: uint64 keeps its 64 bits, so 2**63 is int64 -2**63
        # and 2**64 - 1 is int64 -1
        self.assertEqual(make_sketch([2**63]).get_signature(), make_sketch([-2**63]).get_signature())
        self.assertEqual(make_sketch([2**64 - 1]).get_signature(), make_sketch([-1]).get_signature())

    def test_bad_items_raise(self):
        sk = minhash_sketch(8)
        with self.assertRaises(OverflowError):
            sk.update(2**64)
        with self.assertRaises(OverflowError):
            sk.update(-2**63 - 1)
        with self.assertRaises(TypeError):
            sk.update(None)
        with self.assertRaises(TypeError):
            sk.update([1])
        with self.assertRaises(TypeError):
            sk.update(bytearray(b"a"))
        with self.assertRaises(ValueError):
            sk.update("\ud800")  # a lone surrogate has no UTF-8 form
        # a failed update does not change the sketch
        self.assertTrue(sk.is_empty())

    def test_empty_string_is_ignored(self):
        sk = minhash_sketch(8)
        sk.update("")
        self.assertTrue(sk.is_empty())

    def test_merge_and_jaccard(self):
        a = make_sketch(range(0, 1000))
        b = make_sketch(range(500, 1500))
        union = make_sketch(range(0, 1500))
        a.merge(b)
        self.assertEqual(a.get_signature(), union.get_signature())
        self.assertEqual(union.jaccard(union), 1.0)
        self.assertEqual(minhash_sketch(128, VECTOR_SEED).jaccard(union), 0.0)

        bounds = make_sketch(range(0, 1000)).jaccard_bounds(b)
        self.assertIsInstance(bounds, list)
        self.assertEqual(len(bounds), 3)
        self.assertLessEqual(bounds[0], bounds[1])
        self.assertLessEqual(bounds[1], bounds[2])
        self.assertEqual(bounds[1], make_sketch(range(0, 1000)).jaccard(b))
        with self.assertRaises(ValueError):
            a.jaccard_bounds(b, 4)
        with self.assertRaises(ValueError):
            a.jaccard_bounds(b, 0)
        with self.assertRaises(TypeError):
            a.jaccard_bounds(b, 256)

    def test_empty_sketches(self):
        # docstrings of jaccard and jaccard_bounds: two empty sketches give 1
        e1, e2 = minhash_sketch(128, VECTOR_SEED), minhash_sketch(128, VECTOR_SEED)
        self.assertEqual(e1.jaccard(e2), 1.0)
        self.assertEqual(e1.jaccard_bounds(e2), [1.0, 1.0, 1.0])
        # a merge with an empty sketch on either side
        e1.merge(e2)
        self.assertTrue(e1.is_empty())
        full = make_sketch(range(100))
        e1.merge(full)
        self.assertFalse(e1.is_empty())
        self.assertEqual(e1.get_signature(), full.get_signature())
        before = full.get_signature()
        full.merge(e2)
        self.assertFalse(full.is_empty())
        self.assertEqual(full.get_signature(), before)

    def test_mismatch_raises(self):
        a = make_sketch([1], k=128)
        with self.assertRaises(ValueError):
            a.merge(make_sketch([1], k=64))
        with self.assertRaises(ValueError):
            a.jaccard(make_sketch([1], seed=1))
        with self.assertRaises(ValueError):
            a.merge(make_sketch([1], seed=1))
        # a failed merge does not change the sketch
        self.assertEqual(a.get_signature(), make_sketch([1], k=128).get_signature())

    def test_serialize_round_trip(self):
        for sk in [minhash_sketch(16, VECTOR_SEED), make_sketch(range(100), k=16)]:
            data = sk.serialize()
            self.assertIsInstance(data, bytes)
            self.assertEqual(len(data), sk.get_serialized_size_bytes())
            copy = minhash_sketch.deserialize(data, VECTOR_SEED)
            self.assertEqual(copy.is_empty(), sk.is_empty())
            self.assertEqual(copy.get_num_hashes(), 16)
            self.assertEqual(copy.get_seed(), VECTOR_SEED)
            self.assertEqual(copy.get_seed_hash(), sk.get_seed_hash())
            self.assertEqual(copy.get_signature(), sk.get_signature())
        with self.assertRaises(ValueError):
            minhash_sketch.deserialize(make_sketch([1]).serialize(), VECTOR_SEED + 1)
        with self.assertRaises(ValueError):
            minhash_sketch.deserialize(b"\x01\x01")

    def test_serialized_test_vectors(self):
        # minhash/SPEC.md, "Serialized format, version 1", serialized test vectors, seed = 9001
        self.assertEqual(minhash_sketch(8, VECTOR_SEED).serialize().hex(), "010118010800cc93")
        self.assertEqual(make_sketch([0], k=8).serialize().hex(),
                         "010118000800cc93"
                         "e5ba6ea935449963"
                         "920f5c351a7e613b"
                         "5c0ddc21ad59fb47"
                         "ed7e1f3e16ba1d68"
                         "8dc74d7e4799ad01"
                         "32524c1a7fecef07"
                         "372e1eed0c0d3c4c"
                         "a992a0990dad316f")
        self.assertEqual(make_sketch(["a"], k=1).serialize().hex(), "010118000100cc93" "cd7317756d10f376")

    def test_suggest_num_hashes(self):
        # the same inputs and values as the C++ test "minhash sketch: suggest_num_hashes"
        self.assertEqual(minhash_sketch.suggest_num_hashes(0.5), 1)
        self.assertEqual(minhash_sketch.suggest_num_hashes(0.25), 4)
        self.assertEqual(minhash_sketch.suggest_num_hashes(0.03125), 256)
        self.assertEqual(minhash_sketch.suggest_num_hashes(0.00390625), 16384)
        self.assertEqual(minhash_sketch.suggest_num_hashes(0.3), 3)
        for bad in [0.001953125, 0.0, -0.1, 0.51, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                minhash_sketch.suggest_num_hashes(bad)


class MinHashLshIndexTest(unittest.TestCase):
    def test_index(self):
        # two near-copies (Jaccard similarity 990/1010) and one unrelated set.
        # The items and the seed are fixed, so the result is the same on every run.
        k, num_bands = 128, 32
        near_a = make_sketch(range(0, 1000), k=k)
        near_b = make_sketch(range(10, 1010), k=k)
        other = make_sketch(range(5000, 6000), k=k)

        index = minhash_lsh_index(num_bands, 0.5)
        index.add(7, near_a)
        index.add(2**64 - 1, near_b)
        index.add(3, other)
        self.assertEqual(index.get_num_documents(), 3)

        candidates = index.query_candidates(near_a)
        self.assertIsInstance(candidates, list)
        self.assertEqual(candidates, sorted(candidates))
        self.assertIn(7, candidates)
        self.assertIn(2**64 - 1, candidates)

        duplicates = index.query_duplicates(near_a)
        self.assertEqual(duplicates, [7, 2**64 - 1])
        self.assertTrue(all(isinstance(i, int) for i in duplicates))
        self.assertEqual(index.query_duplicates(other), [3])

        clusters = index.get_duplicate_clusters()
        self.assertEqual(clusters, [[7, 2**64 - 1]])
        self.assertIsInstance(clusters[0], list)

        # a duplicate id raises, and the index does not change
        with self.assertRaises(ValueError):
            index.add(7, other)
        self.assertEqual(index.get_num_documents(), 3)
        # an id outside [0, 2**64) raises
        with self.assertRaises(TypeError):
            index.add(-1, other)
        with self.assertRaises(TypeError):
            index.add(2**64, other)
        # an empty sketch raises
        with self.assertRaises(ValueError):
            index.add(11, minhash_sketch(k, VECTOR_SEED))

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            minhash_lsh_index(0, 0.5)
        with self.assertRaises(ValueError):
            minhash_lsh_index(4, 0.0)
        with self.assertRaises(ValueError):
            minhash_lsh_index(4, 1.5)
        with self.assertRaises(TypeError):
            minhash_lsh_index(65536, 0.5)
        sk = make_sketch([1], k=8)
        with self.assertRaises(TypeError):
            minhash_lsh_index.band_keys(sk, 65536)
        with self.assertRaises(TypeError):
            minhash_lsh_index.get_candidate_probability(0.5, 70000, 1)
        with self.assertRaises(TypeError):
            minhash_lsh_index.suggest_num_bands(70000, 0.5, 0.85)

    def test_band_keys(self):
        sk = make_sketch(range(100), k=16)
        keys = minhash_lsh_index.band_keys(sk, 4)
        self.assertIsInstance(keys, list)
        self.assertEqual(len(keys), 4)
        self.assertTrue(all(0 <= key < 2**64 for key in keys))
        with self.assertRaises(ValueError):
            minhash_lsh_index.band_keys(sk, 3)

    def test_band_key_test_vectors(self):
        # minhash/SPEC.md, "Band keys", band-key test vectors:
        # k = 8, seed = 9001, the signature of the "int64 0" row
        sk = make_sketch([0], k=8)
        expected = {
            1: [0x94D52721200555A7],
            2: [0x8D1264A88D0DABD4, 0x166CAA29D8D75C81],
            4: [0xF3E9632F9F03C03A, 0x27C14135F335F0F4, 0x3723008D9AFFAC4B, 0x2305CD44E2E10767],
            8: [0x417CAFB04294EE6D, 0xE446D225A8C57717, 0x8078FF4970395281, 0x7EC82DB84564B807,
                0x9C90DDEE4659293E, 0x45B310F37D0C1831, 0x8385D5439F3F0B3F, 0x5A7FBBD7340692F6],
        }
        for num_bands, keys in expected.items():
            self.assertEqual(minhash_lsh_index.band_keys(sk, num_bands), keys, num_bands)
        with self.assertRaises(ValueError):
            minhash_lsh_index.band_keys(minhash_sketch(16), 4)

    def test_get_candidate_probability(self):
        # the same inputs and values as the C++ test "minhash lsh: get_candidate_probability"
        p = minhash_lsh_index.get_candidate_probability
        for k, b in [(1, 1), (2, 1), (2, 2), (128, 1), (128, 16), (128, 32), (128, 128), (112, 14)]:
            self.assertEqual(p(0.0, k, b), 0.0)
            self.assertEqual(p(1.0, k, b), 1.0)
        self.assertEqual(p(0.5, 2, 1), 0.25)
        self.assertEqual(p(0.5, 2, 2), 0.75)
        self.assertEqual(p(0.5, 4, 2), 0.4375)
        self.assertEqual(p(0.25, 1, 1), 0.25)
        self.assertAlmostEqual(p(0.5, 128, 32), 0.8732112136229997, delta=1e-12)
        self.assertAlmostEqual(p(0.7, 128, 16), 0.6132677123375208, delta=1e-12)
        self.assertAlmostEqual(p(0.3, 32, 8), 0.06299238131366247, delta=1e-12)
        for args in [(-0.01, 128, 16), (1.01, 128, 16), (float("nan"), 128, 16),
                     (0.5, 0, 1), (0.5, 128, 0), (0.5, 128, 256), (0.5, 128, 3)]:
            with self.assertRaises(ValueError):
                p(*args)

    def test_suggest_num_bands(self):
        # the same inputs and values as the C++ test "minhash lsh: suggest_num_bands"
        s = minhash_lsh_index.suggest_num_bands
        self.assertEqual(s(128, 0.5, 0.85), 32)
        self.assertEqual(s(128, 0.7, 0.85), 32)
        self.assertEqual(s(128, 0.9, 0.85), 16)
        self.assertEqual(s(128, 1.0, 0.85), 1)
        self.assertEqual(s(1, 1.0, 0.85), 1)
        self.assertEqual(s(4, 0.5, 0.85), 4)
        for args in [(4, 0.1, 0.85), (0, 0.5, 0.85), (128, 0.0, 0.85), (128, 0.5, 1.0), (128, 0.5, float("nan"))]:
            with self.assertRaises(ValueError):
                s(*args)


if __name__ == '__main__':
    unittest.main()
