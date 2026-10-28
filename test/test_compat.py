"""
Tests of the compatibility with old JAX (>= 0.4.21).
The fallbacks for old JAX are also tested on new JAX by hiding the new features with mock.
"""
import sys
import types
import unittest
import warnings
from unittest import mock

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from numpy.testing import assert_allclose

from lys_mat import CrystalStructure
from lys_em import TEM, TEMParameter, FunctionSpace
from lys_em import propagator
from lys_em.multislice import multislice, Slices
from lys_em.potentials.crystalPotential import CrystalPotential

ms = sys.modules["lys_em.multislice"]    # lys_em.multislice is the function multislice
jax.config.update("jax_enable_x64", True)


def _map_without_batch_size(f, xs):
    """jax.lax.map of JAX < 0.4.31, which has no batch_size argument."""
    return _lax_map(f, xs)


_lax_map = jax.lax.map


class Map_test(unittest.TestCase):
    """propagator._map should be equivalent to jax.lax.map(f, xs, batch_size=batch), with or without batch_size."""

    def setUp(self):
        self.f = lambda a: (jnp.sin(a[0]) * a[1].sum(), a[0] ** 2)
        self.xs = (jnp.arange(7.0), jnp.arange(14.0).reshape(7, 2))
        self.ref = jax.vmap(self.f)(self.xs)

    def _check(self, batch):
        res = propagator._map(self.f, self.xs, batch)
        for r, ref in zip(res, self.ref):
            self.assertEqual(r.shape, ref.shape)
            assert_allclose(r, ref, rtol=1e-12)

    def test_map(self):
        for batch in [1, 3, 7, 10]:
            self._check(batch)

    def test_fallback(self):
        # n is a multiple of batch, not a multiple of batch, and smaller than batch.
        with mock.patch.object(jax.lax, "map", _map_without_batch_size):
            for batch in [1, 3, 7, 10]:
                self._check(batch)

    def test_fallback_grad(self):
        loss = lambda x: jnp.sum(propagator._map(lambda a: jnp.sin(a) * a, x, 3) ** 2)
        ref = jax.grad(loss)(jnp.arange(7.0))
        with mock.patch.object(jax.lax, "map", _map_without_batch_size):
            assert_allclose(jax.grad(loss)(jnp.arange(7.0)), ref, rtol=1e-12)


class Vma_test(unittest.TestCase):
    """propagator._vma should support both aval.vma and aval.manual_axis_type.varying."""

    def test_vma(self):
        aval = types.SimpleNamespace(vma=frozenset({"i"}))
        with mock.patch.object(jax, "typeof", lambda x: aval, create=True):
            self.assertEqual(propagator._vma(None), frozenset({"i"}))

    def test_manual_axis_type(self):
        aval = types.SimpleNamespace(manual_axis_type=types.SimpleNamespace(varying=frozenset({"i"})))
        with mock.patch.object(jax, "typeof", lambda x: aval, create=True):
            self.assertEqual(propagator._vma(None), frozenset({"i"}))

    @unittest.skipUnless(hasattr(jax, "shard_map") and hasattr(jax, "typeof"), "varying axes are not tracked in old JAX")
    def test_shard_map(self):
        mesh = jax.sharding.Mesh(jax.devices(), ("i",))
        res = {}

        def f(x, y):
            res["x"], res["y"] = propagator._vma(x), propagator._vma(y)
            return x

        x = jnp.zeros((len(jax.devices()), 2))
        jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("i"), P()), out_specs=P("i")))(x, jnp.zeros(2))
        self.assertEqual(set(res["x"]), {"i"})     # sharded: device-varying
        self.assertEqual(set(res["y"]), set())     # replicated


class Version_test(unittest.TestCase):
    """The features are switched according to the version of JAX."""

    def test_host_offload(self):
        self.assertEqual(propagator.HOST_OFFLOAD, hasattr(jax, "memory"))
        self.assertIs(ms.HOST_OFFLOAD, propagator.HOST_OFFLOAD)

    def test_shard_map(self):
        if hasattr(jax, "shard_map"):
            self.assertIs(ms.shard_map, jax.shard_map)
        else:
            # The replication check of the experimental shard_map is disabled.
            self.assertEqual(ms.shard_map.keywords, {"check_rep": False})


class SlicesMode_test(unittest.TestCase):
    """Slices(mode=...) should fall back to "device" when host offloading is not available."""
    path = "test/DataFiles"

    def setUp(self):
        crys = CrystalStructure.loadFrom(self.path + "/Au.cif")
        self.pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=4), crys)
        self.tem = TEM(60e3)

    def _slices(self, mode, offload, backend=None):
        backend = jax.default_backend() if backend is None else backend
        with mock.patch.object(ms, "HOST_OFFLOAD", offload), mock.patch.object(jax, "default_backend", lambda: backend):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s = Slices(self.pot, self.tem, mode=mode, chunk=2)
        return s, [x for x in w if "pinned" in str(x.message)]

    def test_pinned_without_offload(self):
        s, w = self._slices("pinned", False)
        self.assertEqual(s.mode, "device")
        self.assertEqual(len(w), 1)
        self.assertNotEqual(s._sharding.memory_kind, "pinned_host")   # default memory kind of the device

    def test_auto_without_offload(self):
        # "auto" never selects "pinned" in old JAX, even on GPU, and does not warn.
        s, w = self._slices("auto", False, backend="gpu")
        self.assertEqual(s.mode, "device")
        self.assertEqual(len(w), 0)

    def test_auto_cpu(self):
        s, w = self._slices("auto", propagator.HOST_OFFLOAD, backend="cpu")
        self.assertEqual(s.mode, "device")
        self.assertEqual(len(w), 0)

    @unittest.skipUnless(propagator.HOST_OFFLOAD, "host offloading requires JAX >= 0.7.1")
    def test_auto_gpu(self):
        s, w = self._slices("auto", True, backend="gpu")
        self.assertEqual(s.mode, "pinned")
        self.assertEqual(len(w), 0)

    @unittest.skipUnless(propagator.HOST_OFFLOAD, "host offloading requires JAX >= 0.7.1")
    def test_pinned(self):
        s, w = self._slices("pinned", True)
        self.assertEqual(s.mode, "pinned")
        self.assertEqual(len(w), 0)
        self.assertEqual(s._sharding.memory_kind, "pinned_host")


class NoHostOffload_test(unittest.TestCase):
    """Emulate old JAX without host offloading: slices="pinned" should give the same results as "device"."""
    path = "test/DataFiles"

    def setUp(self):
        crys = CrystalStructure.loadFrom(self.path + "/TiO2.cif").createParametrizedCrystal()
        crys = crys.subs({key: value for key, value in crys.defaultParameters.items() if key != "y_O4"})
        self.sym = list(crys.free_symbols)[0]
        self.pot = CrystalPotential(FunctionSpace.fromCrystal(crys, Nx=32, Ny=32, ncells=5), crys)
        self.tem = TEM(60e3, params=[TEMParameter(tilt=[2, phi]) for phi in np.arange(0, 360, 360 / 5)])
        ms._build_calc.cache_clear()     # the compiled functions depend on HOST_OFFLOAD

    def tearDown(self):
        ms._build_calc.cache_clear()

    def _loss(self, v, **opt):
        pot = self.pot.replace(params={self.sym: v})
        return jnp.sum(multislice(pot, self.tem, sum=True, postprocess="square", **opt) ** 2)

    def test_value_and_grad(self):
        opt = dict(slices="pinned", chunk=2, batch=2, group=2)    # Nz = 5 is not a multiple of chunk
        pot = self.pot.replace(params={self.sym: 0.15})
        ref = multislice(pot, self.tem, postprocess="square", slices="device", chunk=None)
        ref_grad = jax.grad(self._loss)(0.15, slices="device", chunk=None)
        ms._build_calc.cache_clear()
        with mock.patch.object(ms, "HOST_OFFLOAD", False), mock.patch.object(propagator, "HOST_OFFLOAD", False):
            with self.assertWarns(UserWarning):
                res = multislice(pot, self.tem, postprocess="square", **opt)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                grad = jax.grad(self._loss)(0.15, **opt)
        assert_allclose(res, ref, rtol=1e-4, atol=1e-6 * np.abs(ref).max())
        assert_allclose(grad, ref_grad, rtol=1e-4)


class MapGroups_test(unittest.TestCase):
    """_map_groups (jax.tree_util instead of jax.tree) should keep the order of the parameters."""

    def test_map_groups(self):
        params = {"a": jnp.arange(12.0), "b": jnp.arange(24.0).reshape(12, 2)}
        f = lambda p: p["a"][:, None] + p["b"]
        ref = f(params)
        for ndev, group in [(1, 3), (1, 12), (2, 2), (3, 4)]:
            assert_allclose(ms._map_groups(f, params, ndev, group, False), ref)
            assert_allclose(ms._map_groups(lambda p: f(p).sum(axis=0), params, ndev, group, True), ref.sum(axis=0))


if __name__ == "__main__":
    unittest.main()
