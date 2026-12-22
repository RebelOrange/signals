import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.vitis.ap_fixed_new import ap_fixed, ap_complex


class ApFixedScalarTests(unittest.TestCase):
    def test_truncation_toward_neg_inf(self):
        x = ap_fixed(8, 4, 0.1875 + 0.0625 / 2)
        self.assertAlmostEqual(float(x), 0.1875)

    def test_round_to_nearest(self):
        x = ap_fixed(8, 4, 0.3, mode='AP_RND')
        self.assertAlmostEqual(float(x), 0.3125)

    def test_wrap_overflow(self):
        x = ap_fixed(8, 4, 9.0)
        self.assertAlmostEqual(float(x), -7.0)

    def test_saturate_overflow(self):
        x = ap_fixed(8, 4, 9.0, overflow='AP_SAT')
        self.assertAlmostEqual(float(x), 7.9375)
        y = ap_fixed(8, 4, -9.0, overflow='AP_SAT')
        self.assertAlmostEqual(float(y), -8.0)

    def test_typed_assignment_truncates_to_lhs_width(self):
        lhs = ap_fixed(8, 4)
        lhs <<= ap_fixed(16, 8, 3.14159)
        self.assertAlmostEqual(float(lhs), 3.125)

    def test_typed_assignment_keeps_lhs_type(self):
        lhs = ap_fixed(8, 4)
        lhs <<= 1.0 / 3.0
        self.assertEqual((lhs.W, lhs.I), (8, 4))

    def test_addition_grows_result_type(self):
        a = ap_fixed(8, 4, 1.5)
        b = ap_fixed(8, 4, 2.25)
        c = a + b
        self.assertEqual((c.W, c.I), (9, 5))
        self.assertAlmostEqual(float(c), 3.75)

    def test_multiplication_full_precision(self):
        a = ap_fixed(8, 4, 1.5)
        b = ap_fixed(8, 4, -2.25)
        c = a * b
        self.assertEqual((c.W, c.I), (16, 8))
        self.assertAlmostEqual(float(c), -3.375)

    def test_large_literal_does_not_wrap(self):
        a = ap_fixed(8, 4, 1.0)
        self.assertAlmostEqual(float(a * 100), 100.0)


class ApFixedArrayTests(unittest.TestCase):
    def test_numpy_round_trip(self):
        data = np.array([0.5, -1.25, 3.0])
        x = ap_fixed(16, 6, data)
        np.testing.assert_allclose(np.asarray(x), data)
        np.testing.assert_allclose(x.to_numpy(), data)

    def test_vector_dot_product(self):
        v = ap_fixed(16, 6, np.array([1.0, 2.0, 3.0]))
        w = ap_fixed(16, 6, np.array([0.5, -1.0, 2.0]))
        d = v @ w
        self.assertAlmostEqual(float(d), 1.0 * 0.5 - 2.0 + 6.0)

    def test_np_dot_and_vdot(self):
        v = ap_fixed(16, 6, np.array([1.0, 2.0]))
        w = np.array([3.0, 4.0])
        self.assertAlmostEqual(float(np.dot(v, w)), 11.0)
        self.assertAlmostEqual(float(np.vdot(v, w)), 11.0)

    def test_matrix_matmul(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[0.5, 0.0], [0.25, 1.0]])
        X = ap_fixed(16, 6, A)
        Y = ap_fixed(16, 6, B)
        Z = X @ Y
        np.testing.assert_allclose(np.asarray(Z), A @ B)

    def test_numpy_matmul_with_ap_operand(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        v = ap_fixed(16, 6, np.array([1.0, -1.0]))
        r = A @ v
        np.testing.assert_allclose(np.asarray(r), A @ np.array([1.0, -1.0]))

    def test_elementwise_division_and_multiply(self):
        a = ap_fixed(16, 6, np.array([1.0, 2.0, 4.0]))
        b = ap_fixed(16, 6, np.array([2.0, 4.0, 8.0]))
        np.testing.assert_allclose(np.asarray(a / b), [0.5, 0.5, 0.5])
        np.testing.assert_allclose(np.asarray(a * b), [2.0, 8.0, 32.0])

    def test_matmul_inplace_into_typed_output(self):
        A = ap_fixed(16, 6, np.eye(2))
        B = ap_fixed(16, 6, np.array([[1.25, 0.0], [0.0, 2.5]]))
        out = ap_fixed(8, 4)
        out <<= A @ B
        np.testing.assert_allclose(np.asarray(out), [[1.25, 0.0], [0.0, 2.5]])
        self.assertEqual((out.W, out.I), (8, 4))

    def test_sum_grows_by_accumulation_bits(self):
        v = ap_fixed(8, 4, np.ones(8) * 0.5)
        s = v.sum()
        self.assertEqual(s.W, 8 + 3)
        self.assertAlmostEqual(float(s), 4.0)

    def test_matrix_vector_shapes(self):
        M = ap_fixed(16, 6, np.arange(6, dtype=float).reshape(2, 3))
        v = ap_fixed(16, 6, np.array([1.0, 0.0, 1.0]))
        r = M @ v
        self.assertEqual(r.shape, (2,))
        np.testing.assert_allclose(np.asarray(r), [2.0, 8.0])


class ApComplexTests(unittest.TestCase):
    def test_complex_round_trip(self):
        data = np.array([1 + 2j, -0.5 + 0.25j])
        z = ap_complex(16, 6, data)
        np.testing.assert_allclose(np.asarray(z), data)

    def test_complex_multiply(self):
        a = ap_complex(16, 6, np.array([1 + 1j, 2 - 1j]))
        b = ap_complex(16, 6, np.array([1 - 1j, 0 + 1j]))
        np.testing.assert_allclose(np.asarray(a * b), np.array([1 + 1j, 2 - 1j]) * np.array([1 - 1j, 1j]))

    def test_complex_matmul(self):
        A = np.array([[1 + 1j, 0], [0, 2j]])
        x = np.array([1.0, 1j])
        Z = ap_complex(16, 6, A) @ ap_complex(16, 6, x)
        np.testing.assert_allclose(np.asarray(Z), A @ x)

    def test_complex_vdot_conjugates_first_argument(self):
        a = ap_complex(16, 6, np.array([1 + 1j, 2]))
        b = ap_complex(16, 6, np.array([1 + 0j, 1j]))
        self.assertAlmostEqual(complex(np.vdot(a, b)), np.vdot(np.array([1 + 1j, 2]), np.array([1, 1j])))

    def test_complex_typed_assignment_truncates_both_parts(self):
        lhs = ap_complex(8, 4)
        lhs <<= ap_complex(16, 8, np.array([3.14159 + 2.71828j]))
        np.testing.assert_allclose(np.asarray(lhs), [3.125 + 2.6875j])

    def test_real_part_and_imag_part_are_ap_fixed(self):
        z = ap_complex(16, 6, np.array([1 + 2j]))
        self.assertIsInstance(z.real, ap_fixed)
        self.assertIsInstance(z.imag, ap_fixed)
        np.testing.assert_allclose(np.asarray(z.imag), [2.0])


if __name__ == '__main__':
    unittest.main()
