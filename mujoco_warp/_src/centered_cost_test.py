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

"""Tests for objective changes in the sparse Newton line search."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest

from mujoco_warp._src import io
from mujoco_warp._src import solver


@wp.kernel
def cost_remainder(
  # In:
  kinds: wp.array[int],
  starts: wp.array[float],
  steps: wp.array[float],
  friction: wp.array[float],
  # Out:
  remainder_out: wp.array[float],
):
  i = wp.tid()
  remainder_out[i] = solver._pyramidal_cost_remainder(kinds[i], 1, 1, 2.0, friction, starts[i], steps[i])


class CenteredCostTest(absltest.TestCase):
  """The line search and stop test must see a small, real change in cost."""

  def test_step_below_spacing_of_total_cost_is_accepted(self):
    """Recover a 0.005 decrease alongside a constant cost of 500,000."""
    xml = """
    <mujoco>
      <option solver="Newton" jacobian="sparse" cone="pyramidal" iterations="10"/>
      <worldbody><body><joint type="slide"/><geom type="sphere" size=".1" mass="1"/></body></worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    m = io.put_model(mjm)
    d = io.make_data(mjm, nworld=1, njmax=4)
    ctx = solver.create_solver_context(m, d)
    d.ne.fill_(1)
    d.nf.zero_()
    d.nefc.fill_(1)
    d.qacc.fill_(0.1)
    d.efc.Ma.fill_(0.1)
    d.qfrc_smooth.zero_()
    d.efc.D.fill_(1.0)
    ctx.Jaref.fill_(1000.0)
    ctx.jv.zero_()
    ctx.gauss.fill_(0.005)
    ctx.search.fill_(-0.1)
    ctx.mv.fill_(-0.1)
    ctx.search_dot.fill_(0.01)
    ctx.done.zero_()

    solver._linesearch_iterative(m, d, ctx, fuse_jv=False)
    np.testing.assert_allclose(d.qacc.numpy(), 0.0, atol=1e-8)
    np.testing.assert_allclose(ctx.cost_change.numpy(), -0.005, atol=1e-8)

    # With a remaining gradient, the actual decrease clears the stop tolerance.
    ctx.grad_dot.fill_(1.0)
    d.solver_niter.zero_()
    nsolving = wp.full(1, 1, dtype=int)
    wp.launch(
      solver.solve_done_cost_change,
      dim=1,
      inputs=[m.nv, m.opt.tolerance, m.opt.iterations, m.stat.meaninertia, ctx.grad_dot, ctx.cost_change, ctx.done],
      outputs=[d.solver_niter, nsolving, ctx.done],
    )
    np.testing.assert_array_equal(d.solver_niter.numpy(), [1])
    np.testing.assert_array_equal(ctx.done.numpy(), [False])

  def test_row_cost_change_across_active_boundaries(self):
    """Compare both directions of travel with independent FP64 row costs."""
    cases = np.array(
      [
        [0, -3.0, 4.0],
        [0, 2.0, -3.0],
        [1, -3.0, 6.0],
        [1, 3.0, -6.0],
        [1, 0.0, 2.0],
        [1, 2.0, -1.0],
        [1, 3.0, 1.0],
        [2, -3.0, 4.0],
        [2, 3.0, -4.0],
        [2, -3.0, -2.0],
        [2, 1.0, 2.0],
        [2, 0.0, 0.0],
      ]
    )
    kinds, x, step = cases.T
    y = x + step

    def cost(residual):
      loss = np.where(np.abs(residual) <= 1.5, residual**2, 3 * (np.abs(residual) - 0.75))
      return np.choose(kinds.astype(int), (residual**2, loss, np.minimum(residual, 0) ** 2))

    derivative = np.choose(kinds.astype(int), (2 * x, np.clip(2 * x, -3, 3), 2 * np.minimum(x, 0)))
    got = wp.empty(len(kinds), dtype=float)
    wp.launch(
      cost_remainder,
      dim=len(kinds),
      inputs=[
        wp.array(kinds, dtype=int),
        wp.array(x, dtype=float),
        wp.array(step, dtype=float),
        wp.array([0.0, 3.0, 0.0], dtype=float),
      ],
      outputs=[got],
    )
    np.testing.assert_allclose(got.numpy() + step * derivative, cost(y) - cost(x), rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
  absltest.main()
