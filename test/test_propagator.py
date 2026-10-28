"""
Tests of the propagator and the internals of multislice for memory and speed
(checkpointed segments, chunks of slices, padding of slices, automatic options and recompilation).
"""
import sys
import types
import unittest
from unittest import mock

import numpy as np
import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from lys_mat import CrystalStructure
from lys_em import TEM, TEMParameter, FunctionSpace
from lys_em import propagator
from lys_em.multislice import multislice, Slices
from lys_em.potentials import interface
from lys_em.potentials.crystalPotential import CrystalPotential

ms = sys.modules["lys_em.multislice"]    # lys_em.multislice is the function multislice
jax.config.update("jax_enable_x64", True)


def _naive(phi, t, Pk):
    """Reference: propagate phi (nprobe, Nx, Ny) through all slices t one by one."""
    for ti in t:
        phi = jnp.fft.ifft2(jnp.fft.fft2(phi * ti) * Pk)
    return phi


def _random(shape, seed):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _slices(nz, seed=0, n=8):
    """Transmission functions close to 1 (nz, n, n)."""
    return jnp.exp(0.3j * jnp.asarray(np.random.default_rng(seed).normal(size=(nz, n, n))))


def _pk(nparams, seed=1, n=8):
    return jnp.exp(1j * jnp.asarray(np.random.default_rng(seed).normal(size=(nparams, n, n))))


class Propagate_test(unittest.TestCase):
    """_propagate splits the slices into checkpointed segments. The results should not depend on it."""

    def test_segments(self):
        phi, Pk = _random((2, 8, 8), 0), _pk(1)[0]
        for nz in [1, 4, 7, 12]:   # one segment (prime), size 2, size 1 (prime), size 3
            t = _slices(nz)
            assert_allclose(propagator._propagate(phi, t, Pk), _naive(phi, t, Pk), rtol=1e-10, atol=1e-12, err_msg=str(nz))

    def test_nvalid(self):
        # Slices after nvalid (padding) are skipped.
        phi, Pk, t = _random((1, 8, 8), 0), _pk(1)[0], _slices(12)
        for nvalid in [0, 5, 12, 20]:
            assert_allclose(propagator._propagate(phi, t, Pk, nvalid), _naive(phi, t[:nvalid], Pk), rtol=1e-10, atol=1e-12, err_msg=str(nvalid))

    def test_grad(self):
        phi, Pk, t = _random((1, 8, 8), 0), _pk(1)[0], _slices(12)
        loss = lambda f: lambda t, Pk: jnp.sum(jnp.abs(f(phi, t, Pk)) ** 2 * jnp.arange(64).reshape(8, 8))
        for a, b in zip(jax.grad(loss(propagator._propagate), argnums=(0, 1))(t, Pk), jax.grad(loss(_naive), argnums=(0, 1))(t, Pk)):
            assert_allclose(a, b, rtol=1e-8, atol=1e-12)


class MakePropagator_test(unittest.TestCase):
    """prop(phi0, Pk, t_r) should not depend on chunk, batch and the padding of the slices."""

    def setUp(self):
        self.nparams, self.nz = 5, 7
        self.phi0, self.Pk, self.t = _random((self.nparams, 1, 8, 8), 0), _pk(self.nparams), _slices(self.nz)
        self.ref = jnp.stack([_naive(p, self.t, pk) for p, pk in zip(self.phi0, self.Pk)])

    def _padded(self, chunk):
        return jnp.pad(self.t, ((0, -self.nz % chunk), (0, 0), (0, 0)), constant_values=1)

    def test_value(self):
        for chunk, batch in [(None, 1), (None, 2), (7, 5), (3, 2), (2, 3), (4, 10)]:
            nslices = None if chunk is None or self.nz % chunk == 0 else self.nz
            t = self.t if nslices is None else self._padded(chunk)
            prop = propagator.make_propagator(chunk=chunk, batch=batch, nslices=nslices)
            assert_allclose(jax.jit(prop)(self.phi0, self.Pk, t), self.ref, rtol=1e-10, atol=1e-12, err_msg=str((chunk, batch)))

    def test_padding_not_one(self):
        # The padded slices are skipped by nslices, whatever their values are.
        t = jnp.concatenate([self.t, jnp.full((2, 8, 8), 5.0 + 0j)])
        prop = propagator.make_propagator(chunk=3, batch=2, nslices=self.nz)
        assert_allclose(prop(self.phi0, self.Pk, t), self.ref, rtol=1e-10, atol=1e-12)

    def test_grad(self):
        def loss(prop):
            return lambda phi0, Pk, t: jnp.sum(jnp.abs(prop(phi0, Pk, t)) ** 2 * jnp.arange(64).reshape(8, 8))
        args = (self.phi0, self.Pk, self.t)
        ref = jax.grad(loss(propagator.make_propagator()), argnums=(0, 1, 2))(*args)
        prop = propagator.make_propagator(chunk=3, batch=2, nslices=self.nz)
        res = jax.grad(loss(prop), argnums=(0, 1, 2))(self.phi0, self.Pk, self._padded(3))
        for a, b in zip(res[:2], ref[:2]):
            assert_allclose(a, b, rtol=1e-8, atol=1e-12)
        assert_allclose(res[2][:self.nz], ref[2], rtol=1e-8, atol=1e-12)
        assert_allclose(res[2][self.nz:], 0, atol=1e-12)    # padding does not contribute


class Slices_test(unittest.TestCase):
    path = "test/DataFiles"

    def setUp(self):
        crys = CrystalStructure.loadFrom(self.path + "/Au.cif")
        self.pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=5, division=1), crys)
        self.tem = TEM(60e3)
        self.t = np.asarray(self.pot.getTransmissionFunction(self.tem))
        self.assertEqual(len(self.t), 5)   # Nz

    def test_no_padding(self):
        for chunk in [None, 1, 5, 8]:
            s = Slices(self.pot, self.tem, mode="device", chunk=chunk)
            self.assertIsNone(s.nslices)
            assert_allclose(s.place(), self.t)

    def test_padding(self):
        # Nz = 5 is padded to 6 (chunk=2) or 6 (chunk=3) by transmission functions of 1.
        for chunk in [2, 3]:
            s = Slices(self.pot, self.tem, mode="device", chunk=chunk)
            self.assertEqual(s.nslices, 5)
            t = np.asarray(s.place())
            self.assertEqual(t.shape, (6, 32, 32))
            assert_allclose(t[:5], self.t)
            assert_allclose(t[5:], 1)

    def test_replicated(self):
        t = Slices(self.pot, self.tem, mode="device").place()
        self.assertTrue(t.sharding.is_fully_replicated)
        self.assertEqual(len(t.sharding.device_set), len(jax.devices()))

    @unittest.skipUnless(propagator.HOST_OFFLOAD, "host offloading requires JAX >= 0.7.1")
    def test_pinned_single_chunk(self):
        # XLA fails for a single chunk with host offloading, so the slices are placed on device.
        for chunk in [None, 5, 8]:
            self.assertEqual(Slices(self.pot, self.tem, mode="pinned", chunk=chunk).mode, "device")
        s = Slices(self.pot, self.tem, mode="pinned", chunk=2)
        self.assertEqual(s.mode, "pinned")
        self.assertEqual(s.place().sharding.memory_kind, "pinned_host")


class AutoOptions_test(unittest.TestCase):
    """chunk is None if all slices fit in device memory, otherwise 16."""

    def setUp(self):
        self.sp = types.SimpleNamespace(N=(128, 128, 100))   # 12 * 100 slices * 128 KiB = 150 MiB in the backward pass

    def _auto(self, backend, free=None):
        dev = types.SimpleNamespace(memory_stats=lambda: {"bytes_limit": free, "bytes_in_use": 0})
        with mock.patch.object(jax, "default_backend", lambda: backend), mock.patch.object(jax, "devices", lambda *a: [dev]):
            return ms._auto_options(self.sp, "auto", "auto", "auto")

    def test_cpu(self):
        self.assertEqual(self._auto("cpu"), (None, 16, 16))

    def test_gpu(self):
        self.assertEqual(self._auto("gpu", free=1 << 30), (None, 16, 16))    # 1 GiB
        self.assertEqual(self._auto("gpu", free=100 << 20), (16, 16, 16))    # 100 MiB

    def test_given(self):
        self.assertEqual(ms._auto_options(self.sp, 3, 4, "auto"), (3, 4, 4))
        self.assertEqual(ms._auto_options(self.sp, None, 4, None), (None, 4, None))


class Recompile_test(unittest.TestCase):
    """multislice should not be recompiled when only the values (potential parameters, tilt) change."""
    path = "test/DataFiles"

    def setUp(self):
        crys = CrystalStructure.loadFrom(self.path + "/TiO2.cif").createParametrizedCrystal()
        crys = crys.subs({key: value for key, value in crys.defaultParameters.items() if key != "y_O4"})
        self.sym = list(crys.free_symbols)[0]
        self.pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=4), crys)
        ms._build_calc.cache_clear()

    def _run(self, v, phi):
        tem = TEM(60e3, params=[TEMParameter(tilt=[2, phi + p]) for p in [0, 90, 180]])
        return multislice(self.pot.replace(params={self.sym: v}), tem, postprocess="square", batch=2, group=2)

    def test_build_calc(self):
        # The jitted function is built once for the same options and shapes.
        self._run(0.15, 0)
        self._run(0.2, 10)
        info = ms._build_calc.cache_info()
        self.assertEqual((info.misses, info.hits), (1, 1))

    def test_trace(self):
        # The jitted function is traced (compiled) only once. prop is called once for each trace.
        traces = []
        make = ms.make_propagator

        def counting(**kwargs):
            prop = make(**kwargs)
            return lambda *args: (traces.append(1), prop(*args))[1]
        with mock.patch.object(ms, "make_propagator", counting):
            self._run(0.15, 0)
            self._run(0.2, 10)
        self.assertEqual(len(traces), 1)

    @unittest.skipUnless(hasattr(interface._phaseToTrans, "_cache_size"), "_cache_size is not available")
    def test_potential(self):
        # The functions to calculate the transmission functions are jitted at module level, not for each call.
        from lys_em.potentials import crystalPotential
        self._run(0.15, 0)
        sizes = interface._phaseToTrans._cache_size(), crystalPotential._calcPhase._cache_size()
        self._run(0.2, 10)
        self.assertEqual((interface._phaseToTrans._cache_size(), crystalPotential._calcPhase._cache_size()), sizes)


class Memory_test(unittest.TestCase):
    """
    Device memory should not depend on the number of slices Nz if chunk is given.
    It is estimated by the memory analysis of the compiled function.
    """

    def _temp(self, nz, chunk, pinned=False, grad=False, n=32):
        """Temporary device memory (bytes) to propagate 2 parameters through nz slices."""
        mesh = jax.sharding.Mesh(jax.devices()[:1], ("i",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(), **({"memory_kind": "pinned_host"} if pinned else {}))
        t = jax.device_put(jnp.ones((nz, n, n), complex), sharding)
        phi0, Pk = jnp.ones((2, 1, n, n), complex), jnp.ones((2, n, n), complex)
        prop = propagator.make_propagator(chunk=chunk, batch=1)
        f = lambda t: jnp.sum(jnp.abs(prop(phi0, Pk, t)) ** 2)
        stats = jax.jit(jax.grad(f) if grad else f).lower(t).compile().memory_analysis()
        if stats is None or not stats.temp_size_in_bytes:
            self.skipTest("memory analysis is not available")
        return stats.temp_size_in_bytes

    def test_forward(self):
        # The slices are processed chunk by chunk, so temporary memory does not depend on Nz.
        temp = [self._temp(nz, 4) for nz in [8, 32, 128]]
        self.assertEqual(temp[0], temp[1])
        self.assertEqual(temp[0], temp[2])

    @unittest.skipUnless(propagator.HOST_OFFLOAD and jax.default_backend() == "gpu", "host offloading on GPU is required")
    def test_grad_pinned(self):
        # In the backward pass, the wave functions at the beginning of each chunk and the gradients of the slices
        # are placed on host, so that device memory is (almost) independent of Nz.
        # Measured on RTX PRO 4000 (JAX 0.9.2): 37 MiB for Nz = 16, 64, 128 with "pinned", and 61, 133, 229 MiB without.
        n, slice_bytes = 256, 256 * 256 * 16    # a slice (1 MiB) is much larger than small constant buffers
        small, large = self._temp(16, 4, True, True, n), self._temp(128, 4, True, True, n)
        self.assertLess(large - small, slice_bytes)
        # Without host offloading, device memory increases with Nz (check that this test can detect it).
        small, large = self._temp(16, 4, False, True, n), self._temp(128, 4, False, True, n)
        self.assertGreater(large - small, 100 * slice_bytes)


class Misc_test(unittest.TestCase):
    path = "test/DataFiles"

    def test_matmul_precision(self):
        # TF32 on GPU changes the results and gradients.
        self.assertEqual(jax.config.jax_default_matmul_precision, "highest")

    def test_use_checkpoint(self):
        # use_checkpoint is kept for compatibility and does not change the results.
        crys = CrystalStructure.loadFrom(self.path + "/Au.cif")
        pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=4), crys)
        tem = TEM(60e3, params=[TEMParameter(tilt=[1, 0]), TEMParameter(tilt=[1, 90])])
        assert_allclose(multislice(pot, tem, use_checkpoint=True), multislice(pot, tem, use_checkpoint=False))

    def test_group_none(self):
        # group=None computes all parameters in a single call.
        crys = CrystalStructure.loadFrom(self.path + "/Au.cif")
        pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=4), crys)
        tem = TEM(60e3, params=[TEMParameter(tilt=[1, phi]) for phi in range(0, 360, 72)])
        ref = multislice(pot, tem, postprocess="square", group=1)
        assert_allclose(multislice(pot, tem, postprocess="square", group=None), ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())


if __name__ == "__main__":
    unittest.main()
