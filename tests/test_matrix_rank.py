"""The vectorized screening step must preserve every returned binary64 score."""

from importlib.util import find_spec
import math
from operator import mul
import struct
import sys
import unittest
from unittest.mock import patch

from memory_framework.hybrid_rank import _unit, rank_method_groups, rank_units


def reference(query, units, omit, limit):
    scores = [(math.fsum(map(mul, query, unit)), key) for key, unit in units.items()
              if key != omit and unit is not None]
    return [{"id": key, "similarity": score}
            for score, key in sorted(scores, key=lambda item: (-item[0], item[1]))[:limit]]


class MatrixRankTests(unittest.TestCase):
    def test_grouped_ranking_preserves_interleaved_ties_and_omits_only_the_anchor(self):
        query=(1.,0.,0.)
        def unit(a,b):
            return memoryview(struct.pack("=3d",0.,a,b)).cast("d")
        units={"e":unit(1,0),"d":unit(0,1),"c":unit(0,-1),"a":unit(1,0),"b":unit(0,1),
               "missing":None,"omit":query,"z":(-1.,0.,0.)}
        for limit in range(1,8):
            ranked,extra=rank_method_groups(query,units,"omit",limit)
            self.assertEqual(ranked,reference(query,units,"omit",limit))
            self.assertTrue({r["id"] for r in extra}.isdisjoint(r["id"] for r in ranked))
        self.assertEqual(rank_method_groups(query,units,"omit",4)[1],[{"id":"z","similarity":-1.}])

    @unittest.skipUnless(find_spec("numpy"), "NumPy acceleration unavailable")
    def test_near_ties_across_blocks_keep_exact_scores_and_id_order(self):
        # Most rows point away from the query. Twelve genuinely different vectors
        # land within roundoff at the cutoff, alongside a lexicographically late tie.
        dimension = 512
        query = _unit([(-1) ** i * (1 + (i % 3) / 4) for i in range(dimension)])
        opposite = tuple(-x for x in query)
        units = {f"row-{i:04d}": opposite for i in range(1031)}
        for i in range(12):
            row = list(query)
            row[i] += (i + 1) * 2e-9
            unit = _unit(row)
            # Match the native buffer shape produced by SQLite's unit reader.
            units[f"row-{(i * 91):04d}"] = memoryview(struct.pack(f"={dimension}d", *unit)).cast("d")
        units.update({"z-tie": units["row-0000"], "a-tie": units["row-0000"],
                      "missing": None, "omit": ()})
        for limit in (1, 8, 16):
            with self.subTest(limit=limit):
                expected = reference(query, units, "omit", limit)
                result = rank_units(query, units, "omit", limit)
                self.assertEqual(result, expected)
                self.assertEqual([r["similarity"].hex() for r in result],
                                 [r["similarity"].hex() for r in expected])

    def test_standard_library_only_keeps_exact_order(self):
        query = _unit(range(256))
        units = {str(i): query for i in range(257, -1, -1)}
        expected = reference(query, units, "0", 8)
        with patch.dict(sys.modules, {"numpy": None}):
            self.assertEqual(rank_units(query, units, "0", 8), expected)

    def test_late_wrong_dimension_is_rejected_even_when_top_eight_are_full(self):
        query = _unit(range(256))
        units = {str(i): query for i in range(1030)}
        units["wrong"] = (0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "one dimension"):
            rank_units(query, units, None, 8)
