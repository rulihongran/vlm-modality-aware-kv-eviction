"""CPU checks for the sequence-position to image-patch mapping."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/visualize_retained_kv.py'
spec = importlib.util.spec_from_file_location('retained_kv_visualization', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PatchMappingTest(unittest.TestCase):
    def test_noncontiguous_image_positions_and_text_are_distinguished(self):
        result = module.patch_mask([2, 3, 5, 6],
                                   [[0, 2, 5, 8], [3, 6, 9, 10]],
                                   [[True] * 4, [True] * 4])
        np.testing.assert_array_equal(result, [[1, 0, 1, 0], [0, 1, 0, 1]])
        np.testing.assert_array_equal(result.mean(0), [0.5] * 4)

    def test_invalid_fillers_do_not_appear_as_retained_patches(self):
        result = module.patch_mask([2, 3, 4], [[2, 3, 4]], [[True, False, False]])
        np.testing.assert_array_equal(result, [[1, 0, 0]])

    def test_shared_visual_selection_is_identical_across_heads(self):
        result = module.patch_mask([2, 3, 4, 5], [[2, 5], [2, 5]],
                                   [[True, True], [True, True]])
        np.testing.assert_array_equal(result.mean(0), [1, 0, 0, 1])

    def test_rejects_wrong_metadata_shape(self):
        with self.assertRaises(ValueError):
            module.patch_mask([2, 3], [[2, 3]], [[True]])


if __name__ == '__main__':
    unittest.main()
