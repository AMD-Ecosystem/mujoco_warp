# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Verify CPU Cholesky solves when cooperative GPU kernels are enabled."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp
from absl.testing import absltest

from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src import types


class CpuCholeskyTest(absltest.TestCase):
  """Both CPU solver entry points must solve every row of the input."""

  def setUp(self):
    super().setUp()
    self.h = wp.array([[[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 2.0]]], dtype=float, device="cpu")
    self.rhs = wp.array([[6.0, 6.0, 0.0]], dtype=float, device="cpu")
    self.result = wp.zeros((1, 3), dtype=float, device="cpu")
    self.data = SimpleNamespace(nworld=1)

  def test_newton(self):
    """A CPU Newton correction includes rows beyond lane zero."""
    model = SimpleNamespace(nv=3, nv_pad=3, block_dim=SimpleNamespace(update_gradient_cholesky=64))
    ctx = SimpleNamespace(grad=self.rhs, h=self.h, done=wp.zeros(1, dtype=bool, device="cpu"), Mgrad=self.result)
    with wp.ScopedDevice("cpu"), patch.object(solver, "_USE_BATCHED_CHOLESKY", True):
      solver._cholesky_factorize_solve(model, self.data, ctx)
    np.testing.assert_allclose(self.result.numpy(), [[1, 2, -1]], rtol=1e-6, atol=1e-6)

  def test_dense_inertia(self):
    """The dense CPU inertia solve also uses its single-lane implementation."""
    tile = types.TileSet(adr=wp.array([0], dtype=int, device="cpu"), size=3)
    model = SimpleNamespace(M_tiles=[tile], block_dim=SimpleNamespace(cholesky_factorize_solve=64))
    factor = wp.zeros((1, 3, 3), dtype=float, device="cpu")
    with wp.ScopedDevice("cpu"), patch.object(smooth, "_USE_BATCHED_CHOLESKY", True):
      smooth._factor_solve_i_dense(model, self.data, self.h, self.result, self.rhs, factor)
    np.testing.assert_allclose(self.result.numpy(), [[1, 2, -1]], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
  absltest.main()
