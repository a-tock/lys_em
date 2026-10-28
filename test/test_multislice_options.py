"""
Tests of multislice for the options that are not covered by test_multislice.py:
gradients compared with finite differences, probe arrays, postprocess, mesh, and multiple devices.
"""
import os
import subprocess
import sys
import textwrap
import unittest

import numpy as np
import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from lys_mat import CrystalStructure
from lys_em import TEM, TEMParameter, FunctionSpace
from lys_em import propagator
from lys_em.multislice import multislice
from lys_em.potentials.crystalPotential import CrystalPotential

jax.config.update("jax_enable_x64", True)

# Options for memory and speed. "pinned" falls back to "device" (with a warning) in JAX < 0.7.1.
OPTIONS = [dict(), dict(batch=2, group=2), dict(slices="pinned", chunk=2, batch=2, group=2)] if propagator.HOST_OFFLOAD else [dict(), dict(batch=2, group=2), dict(chunk=2, batch=2, group=2)]


def _tio2(path, ncells=4, N=32):
    crys = CrystalStructure.loadFrom(path + "/TiO2.cif").createParametrizedCrystal()
    crys = crys.subs({key: value for key, value in crys.defaultParameters.items() if key != "y_O4"})
    sym = list(crys.free_symbols)[0]
    return CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=N, Ny=N, ncells=ncells), crys), sym


class Gradient_test(unittest.TestCase):
    """jax.grad of multislice should agree with finite differences for all options."""
    path = "test/DataFiles"

    def setUp(self):
        self.pot, self.sym = _tio2(self.path)
        self.weight = jnp.asarray(np.random.default_rng(0).random((32, 32)))

    def _loss(self, y, Cs, theta, **opt):
        pot = self.pot.replace(params={self.sym: y})
        tem = TEM(60e3, Cs=Cs, params=[TEMParameter(tilt=[theta, phi]) for phi in [0, 60, 120]])
        return jnp.sum(multislice(pot, tem, sum=True, postprocess="square", **opt) * self.weight)   # the image depends on Cs

    def _fd(self, x, h, **opt):
        """Central finite differences for each argument."""
        res = []
        for i in range(len(x)):
            d = np.zeros(len(x))
            d[i] = h[i]
            res.append((self._loss(*(x + d), **opt) - self._loss(*(x - d), **opt)) / (2 * h[i]))
        return np.array(res)

    def test_grad(self):
        # y_O4, Cs (A), tilt (deg). The loss oscillates rapidly with Cs, so its step is small.
        # The step of tilt is large because tilt is float32 in TEM.asdict.
        x, h = np.array([0.3, 1e7, 1.0]), np.array([1e-5, 1e0, 1e-2])
        fd = self._fd(x, h)
        for opt in OPTIONS:
            grad = np.array(jax.grad(lambda *x: self._loss(*x, **opt), argnums=(0, 1, 2))(*x))
            assert_allclose(grad, fd, rtol=1e-4, err_msg=str(opt))

    def test_grad_vector(self):
        # A single array for the parameters of both the potential and the TEM (e.g. for optimizers).
        # The gradients through the potential and through the TEM should be placed on the same device.
        x = np.array([0.3, 1e7, 1.0])
        ref = np.array(jax.grad(lambda *x: self._loss(*x), argnums=(0, 1, 2))(*x))
        for opt in OPTIONS:
            grad = jax.grad(lambda x: self._loss(*x, **opt))(jnp.asarray(x))
            assert_allclose(grad, ref, rtol=1e-8, err_msg=str(opt))


class Probe_test(unittest.TestCase):
    """A probe array (modes, Nx, Ny): the waves of the modes are summed, and the options do not change the results."""
    path = "test/DataFiles"

    def setUp(self):
        self.pot, sym = _tio2(self.path)
        self.pot = self.pot.replace(params={sym: 0.3})
        self.tem = TEM(60e3, params=[TEMParameter(tilt=[1, phi]) for phi in [0, 72, 144, 216, 288]])
        rng = np.random.default_rng(0)
        self.probe = jnp.asarray(rng.normal(size=(2, 32, 32)) + 1j * rng.normal(size=(2, 32, 32)))

    def test_modes(self):
        # The waves of the modes are summed. The modes are normalized together, so two identical modes give sqrt(2) times one mode.
        one = multislice(self.pot, self.tem, probe=self.probe[:1])
        two = multislice(self.pot, self.tem, probe=jnp.concatenate([self.probe[:1]] * 2))
        self.assertEqual(two.shape, (5, 32, 32))
        assert_allclose(two, np.sqrt(2) * one, rtol=1e-8, atol=1e-10 * np.abs(one).max())

    def test_options(self):
        ref = multislice(self.pot, self.tem, probe=self.probe, postprocess="square")
        for opt in OPTIONS[1:]:
            res = multislice(self.pot, self.tem, probe=self.probe, postprocess="square", **opt)
            assert_allclose(res, ref, rtol=1e-6, atol=1e-8 * np.abs(ref).max(), err_msg=str(opt))


class Postprocess_test(unittest.TestCase):
    path = "test/DataFiles"

    def setUp(self):
        self.pot, sym = _tio2(self.path)
        self.pot = self.pot.replace(params={sym: 0.3})
        self.tem = TEM(60e3, params=[TEMParameter(tilt=[1, phi]) for phi in [0, 120, 240]])

    def test_postprocess(self):
        phi = multislice(self.pot, self.tem)
        self.assertEqual(phi.shape, (3, 32, 32))
        self.assertTrue(jnp.iscomplexobj(phi))
        check = lambda res, ref: assert_allclose(res, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max())
        check(multislice(self.pot, self.tem, postprocess="square"), jnp.abs(phi) ** 2)
        check(multislice(self.pot, self.tem, postprocess="diffraction"), jnp.abs(jnp.fft.fft2(phi)) ** 2)
        check(multislice(self.pot, self.tem, postprocess=lambda x: x * 2), phi * 2)
        check(multislice(self.pot, self.tem, sum=True), phi.sum(axis=0))

    def test_single(self):
        # The axis of parameters is removed for a single parameter.
        res = multislice(self.pot, TEM(60e3, params=[TEMParameter(tilt=[1, 0])]), postprocess="square")
        self.assertEqual(res.shape, (32, 32))

    def test_scalar(self):
        # postprocess may return a scalar for each parameter.
        res = multislice(self.pot, self.tem, postprocess=lambda x: jnp.sum(jnp.abs(x) ** 2))
        ref = jnp.sum(multislice(self.pot, self.tem, postprocess="square"), axis=(1, 2))
        assert_allclose(res, ref, rtol=1e-8)
        assert_allclose(multislice(self.pot, self.tem, postprocess=lambda x: jnp.sum(jnp.abs(x) ** 2), sum=True), ref.sum(), rtol=1e-8)


class Mesh_test(unittest.TestCase):
    """The name of the axis of the mesh should not change the results."""
    path = "test/DataFiles"

    def test_mesh(self):
        pot, sym = _tio2(self.path)
        pot = pot.replace(params={sym: 0.3})
        tem = TEM(60e3, params=[TEMParameter(tilt=[1, phi]) for phi in [0, 120, 240]])
        mesh = jax.sharding.Mesh(jax.devices(), ("j",))
        for sum in [False, True]:
            ref = multislice(pot, tem, postprocess="square", sum=sum)
            assert_allclose(multislice(pot, tem, postprocess="square", sum=sum, mesh=mesh), ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max())


_MULTI_DEVICE = """
import warnings
import numpy as np
import jax, jax.numpy as jnp
from numpy.testing import assert_allclose
jax.config.update("jax_enable_x64", True)
warnings.simplefilter("ignore")
from lys_em import TEM, TEMParameter, propagator
from lys_em.multislice import multislice
import test.test_multislice_options as t

assert len(jax.devices()) == 2
pot, sym = t._tio2("test/DataFiles")
# "pinned" is not used: on CPU, host memory is the same as device memory, and the gradient fails for fake multiple CPU devices.
options = [dict(), dict(batch=2, group=2), dict(chunk=2, batch=2, group=2), dict(group=1), dict(group=None)]
one = jax.sharding.Mesh(jax.devices()[:1], ("i",))
tem = TEM(60e3, params=[TEMParameter(tilt=[1, phi]) for phi in np.arange(0, 360, 360 / 5)])   # 5 parameters on 2 devices
for opt in options:
    for sum in [False, True]:
        p = pot.replace(params={sym: 0.3})
        ref = multislice(p, tem, postprocess="square", sum=sum, mesh=one)
        res = multislice(p, tem, postprocess="square", sum=sum, **opt)
        assert_allclose(res, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max(), err_msg=str((opt, sum)))
    loss = lambda y, mesh=None: jnp.sum(multislice(pot.replace(params={sym: y}), tem, postprocess="square", sum=True, mesh=mesh, **opt) ** 2)
    assert_allclose(jax.grad(loss)(0.3), jax.grad(lambda y: loss(y, one))(0.3), rtol=1e-6, err_msg=str(opt))
print("OK")
"""


class MultiDevice_test(unittest.TestCase):
    """
    Parameters are distributed to the devices and padded. The results on 2 devices should be the same as on 1 device.
    Run in a subprocess with 2 CPU devices, because the number of devices cannot be changed after JAX is initialized.
    """

    def test_two_devices(self):
        env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2", JAX_PLATFORMS="cpu")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if "PYTHONPATH" in env else []))
        res = subprocess.run([sys.executable, "-c", textwrap.dedent(_MULTI_DEVICE)], cwd=root, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
