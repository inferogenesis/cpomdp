"""CanonicalGaussian: the FFG message algebra (DECISIONS.md ADR-012).

Each oracle here is computed independently of the implementation under test, by plain
NumPy, a different formula path or a literal dense slice. None imports or re-derives
the kernel's own maths.

The spec these tests pin (mirrors ``Belief`` in types.py for shape/validation):

- ``CanonicalGaussian(precision, potential)`` stores Λ = Σ⁻¹ and h = Σ⁻¹μ.
  ``precision`` PSD (not necessarily definite — an uncombined message can be
  rank-deficient); ``potential`` 1-D, shape-matched; both finite.
- ``.to_moment() -> (mean, cov)`` requires `precision` positive-DEFINITE
  (raises clearly on a singular precision, never returns inf/NaN silently).
- ``__add__`` is the factor product: exact elementwise addition of
  ``(precision, potential)`` — no inversion, ever.
- ``.marginalize(over)`` eliminates the indices in `over` via the Schur
  complement, returning the canonical Gaussian on the remaining indices in
  ascending order.
- Registered JAX pytree (leaves: precision, potential) — jit/vmap/grad-clean.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cpomdp.ffg._message import CanonicalGaussian


def _spd(rng, n):
    """A random n x n symmetric positive-definite matrix (independent of the
    implementation: plain NumPy, A @ A.T + jitter)."""
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def _random_system(rng, n):
    """A random (mean, cov) pair and its canonical-form (precision, potential)."""
    cov = _spd(rng, n)
    mean = rng.standard_normal(n)
    precision = np.linalg.inv(cov)
    potential = precision @ mean
    return mean, cov, precision, potential


# --- Construction / validation -----------------------------------------------


def _valid_kwargs(**overrides):
    kwargs = {
        "precision": [[2.0, 0.0], [0.0, 3.0]],
        "potential": [1.0, -1.0],
    }
    kwargs.update(overrides)
    return kwargs


class TestConstruction:
    def test_valid_message_stores_what_you_passed(self):
        m = CanonicalGaussian(**_valid_kwargs())
        np.testing.assert_array_equal(m.precision, [[2.0, 0.0], [0.0, 3.0]])
        np.testing.assert_array_equal(m.potential, [1.0, -1.0])

    def test_coerces_lists_to_float64_arrays(self):
        m = CanonicalGaussian(precision=[[1, 0], [0, 1]], potential=[0, 1])
        assert isinstance(m.potential, jax.Array)
        assert m.potential.dtype == jnp.float64

    def test_ndim_reports_dimension(self):
        assert CanonicalGaussian(**_valid_kwargs()).ndim == 2
        assert CanonicalGaussian(precision=[[1.0]], potential=[0.0]).ndim == 1

    def test_rejects_potential_not_1D(self):
        with pytest.raises(ValueError, match="1-D"):
            CanonicalGaussian(precision=[[1.0]], potential=[[0.0]])

    def test_rejects_nonfinite_potential(self):
        with pytest.raises(ValueError, match="finite"):
            CanonicalGaussian(**_valid_kwargs(potential=[1.0, float("nan")]))

    def test_rejects_precision_not_2D(self):
        with pytest.raises(ValueError, match="2-D"):
            CanonicalGaussian(precision=[1.0, 0.0], potential=[0.0, 0.0])

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="match"):
            CanonicalGaussian(precision=[[1.0]], potential=[0.0, 0.0])

    def test_rejects_asymmetric_precision(self):
        with pytest.raises(ValueError, match="symmetric"):
            CanonicalGaussian(precision=[[1.0, 0.2], [0.9, 1.0]], potential=[0.0, 0.0])

    def test_rejects_indefinite_precision(self):
        # eigenvalues (-1, 3): a genuinely impossible precision matrix.
        with pytest.raises(ValueError, match="positive-semi-definite"):
            CanonicalGaussian(precision=[[1.0, 2.0], [2.0, 1.0]], potential=[0.0, 0.0])

    def test_accepts_singular_precision(self):
        # A not-yet-combined message: zero precision is a legitimate "no
        # information yet" potential, not an error at construction time.
        CanonicalGaussian(precision=[[0.0, 0.0], [0.0, 0.0]], potential=[0.0, 0.0])


# --- Round-trip to moment form -------------------------------------------------


class TestRoundTrip:
    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_round_trips_to_moment_form(self, n):
        rng = np.random.default_rng(0)
        for _ in range(5):
            mean, cov, precision, potential = _random_system(rng, n)
            out_mean, out_cov = CanonicalGaussian(precision, potential).to_moment()
            np.testing.assert_allclose(out_mean, mean, atol=1e-8)
            np.testing.assert_allclose(out_cov, cov, atol=1e-8)

    def test_to_moment_rejects_singular_precision(self):
        m = CanonicalGaussian(precision=[[0.0, 0.0], [0.0, 0.0]], potential=[0.0, 0.0])
        with pytest.raises(ValueError, match="positive-definite"):
            m.to_moment()


# --- Moment-form constructor (from_moment) -------------------------------------


class TestFromMoment:
    def test_matches_numpy_canonical_parameters(self):
        rng = np.random.default_rng(7)
        mean, cov, expected_precision, expected_potential = _random_system(rng, 3)
        msg = CanonicalGaussian.from_moment(mean, cov)
        np.testing.assert_allclose(msg.precision, expected_precision, atol=1e-9)
        np.testing.assert_allclose(msg.potential, expected_potential, atol=1e-9)

    def test_coerces_lists_to_float64_arrays(self):
        msg = CanonicalGaussian.from_moment([1, -2], [[2, 0], [0, 4]])
        assert isinstance(msg.precision, jax.Array)
        assert isinstance(msg.potential, jax.Array)
        assert msg.precision.dtype == jnp.float64
        assert msg.potential.dtype == jnp.float64
        np.testing.assert_allclose(msg.precision, [[0.5, 0.0], [0.0, 0.25]])
        np.testing.assert_allclose(msg.potential, [0.5, -0.5])

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_round_trips_through_to_moment(self, n):
        rng = np.random.default_rng(8)
        for _ in range(5):
            mean, cov, _, _ = _random_system(rng, n)
            out_mean, out_cov = CanonicalGaussian.from_moment(mean, cov).to_moment()
            np.testing.assert_allclose(out_mean, mean, atol=1e-9)
            np.testing.assert_allclose(out_cov, cov, atol=1e-9)

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_to_moment_round_trips_through_from_moment(self, n):
        rng = np.random.default_rng(9)
        for _ in range(5):
            _, _, precision, potential = _random_system(rng, n)
            original = CanonicalGaussian(precision, potential)
            rebuilt = CanonicalGaussian.from_moment(*original.to_moment())
            np.testing.assert_allclose(rebuilt.precision, original.precision, atol=1e-9)
            np.testing.assert_allclose(rebuilt.potential, original.potential, atol=1e-9)

    def test_rejects_mean_not_1D(self):
        with pytest.raises(ValueError, match="1-D"):
            CanonicalGaussian.from_moment([[0.0]], [[1.0]])

    def test_rejects_nonfinite_mean(self):
        with pytest.raises(ValueError, match="finite"):
            CanonicalGaussian.from_moment([1.0, float("nan")], [[1.0, 0.0], [0.0, 1.0]])

    def test_rejects_covariance_not_2D(self):
        with pytest.raises(ValueError, match="2-D"):
            CanonicalGaussian.from_moment([0.0, 0.0], [1.0, 1.0])

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="match"):
            CanonicalGaussian.from_moment([0.0, 0.0], [[1.0]])

    def test_rejects_asymmetric_covariance(self):
        with pytest.raises(ValueError, match="symmetric"):
            CanonicalGaussian.from_moment([0.0, 0.0], [[1.0, 0.2], [0.9, 1.0]])

    def test_rejects_indefinite_covariance(self):
        with pytest.raises(ValueError, match="positive-definite"):
            CanonicalGaussian.from_moment([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])

    def test_rejects_singular_covariance(self):
        with pytest.raises(ValueError, match="positive-definite"):
            CanonicalGaussian.from_moment([0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]])

    def test_jit_agrees_with_eager(self):
        rng = np.random.default_rng(10)
        mean, cov, _, _ = _random_system(rng, 3)

        def build(mu, sigma):
            msg = CanonicalGaussian.from_moment(mu, sigma)
            return msg.precision, msg.potential

        eager = CanonicalGaussian.from_moment(mean, cov)
        jitted_precision, jitted_potential = jax.jit(build)(
            jnp.asarray(mean), jnp.asarray(cov)
        )
        np.testing.assert_allclose(jitted_precision, eager.precision, atol=1e-12)
        np.testing.assert_allclose(jitted_potential, eager.potential, atol=1e-12)

    def test_vmap_over_batch(self):
        means = jnp.array([[1.0, 0.0], [0.0, 2.0]])
        covs = jnp.stack([jnp.eye(2), 2.0 * jnp.eye(2)])
        msgs = jax.vmap(CanonicalGaussian.from_moment)(means, covs)
        np.testing.assert_allclose(msgs.precision, [jnp.eye(2), 0.5 * jnp.eye(2)])
        np.testing.assert_allclose(msgs.potential, [[1.0, 0.0], [0.0, 1.0]])

    def test_grad_through_from_moment_and_to_moment(self):
        cov = jnp.array([[2.0, 0.3], [0.3, 1.5]])

        def round_trip_mean0(mu):
            out_mean, _ = CanonicalGaussian.from_moment(mu, cov).to_moment()
            return out_mean[0]

        grad = jax.grad(round_trip_mean0)(jnp.array([1.0, -1.0]))
        np.testing.assert_allclose(grad, [1.0, 0.0], atol=1e-12)


# --- Factor product (__add__) --------------------------------------------------


class TestFactorProduct:
    def test_add_is_exact_elementwise_sum(self):
        a = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 2.0]], potential=[1.0, 0.0])
        b = CanonicalGaussian(precision=[[3.0, 0.0], [0.0, 1.0]], potential=[0.0, 2.0])
        c = a + b
        np.testing.assert_array_equal(c.precision, [[4.0, 0.0], [0.0, 3.0]])
        np.testing.assert_array_equal(c.potential, [1.0, 2.0])

    def test_add_is_commutative(self):
        rng = np.random.default_rng(1)
        _, _, p1, h1 = _random_system(rng, 3)
        _, _, p2, h2 = _random_system(rng, 3)
        a, b = CanonicalGaussian(p1, h1), CanonicalGaussian(p2, h2)
        left, right = a + b, b + a
        np.testing.assert_array_equal(left.precision, right.precision)
        np.testing.assert_array_equal(left.potential, right.potential)

    def test_add_is_associative(self):
        rng = np.random.default_rng(2)
        _, _, p1, h1 = _random_system(rng, 3)
        _, _, p2, h2 = _random_system(rng, 3)
        _, _, p3, h3 = _random_system(rng, 3)
        a, b, c = (
            CanonicalGaussian(p1, h1),
            CanonicalGaussian(p2, h2),
            CanonicalGaussian(p3, h3),
        )
        left, right = (a + b) + c, a + (b + c)
        np.testing.assert_allclose(left.precision, right.precision, rtol=1e-12)
        np.testing.assert_allclose(left.potential, right.potential, rtol=1e-12)

    def test_add_rejects_shape_mismatch(self):
        a = CanonicalGaussian(precision=[[1.0]], potential=[0.0])
        b = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 1.0]], potential=[0.0, 0.0])
        with pytest.raises(ValueError, match="shape"):
            a + b

    def test_add_never_inverts(self, monkeypatch):
        # The whole point of canonical form: the factor product is addition,
        # never an inversion. Patch both inv and solve to explode, then prove
        # __add__ still works.
        def boom(*args, **kwargs):
            raise AssertionError("__add__ must not invert anything")

        monkeypatch.setattr(jnp.linalg, "inv", boom)
        monkeypatch.setattr(jnp.linalg, "solve", boom)
        a = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 2.0]], potential=[1.0, 0.0])
        b = CanonicalGaussian(precision=[[3.0, 0.0], [0.0, 1.0]], potential=[0.0, 2.0])
        c = a + b
        np.testing.assert_array_equal(c.precision, [[4.0, 0.0], [0.0, 3.0]])


# --- Belief division (__sub__) -------------------------------------------------


class TestBeliefDivision:
    """Division is the inverse of the factor product — the distribute pass divides
    out a child's back-message before sending down. Unlike ``__add__`` it must *not*
    validate: dividing out evidence legally leaves an indefinite precision.
    """

    def test_sub_is_exact_elementwise_difference(self):
        a = CanonicalGaussian(precision=[[4.0, 0.0], [0.0, 3.0]], potential=[1.0, 2.0])
        b = CanonicalGaussian(precision=[[3.0, 0.0], [0.0, 1.0]], potential=[0.0, 2.0])
        c = a - b
        np.testing.assert_array_equal(c.precision, [[1.0, 0.0], [0.0, 2.0]])
        np.testing.assert_array_equal(c.potential, [1.0, 0.0])

    def test_sub_inverts_add(self):
        # Division undoes the factor product: (a + b) - b == a.
        rng = np.random.default_rng(3)
        _, _, p1, h1 = _random_system(rng, 3)
        _, _, p2, h2 = _random_system(rng, 3)
        a, b = CanonicalGaussian(p1, h1), CanonicalGaussian(p2, h2)
        back = (a + b) - b
        np.testing.assert_allclose(back.precision, a.precision, rtol=1e-12)
        np.testing.assert_allclose(back.potential, a.potential, rtol=1e-12)

    def test_sub_allows_indefinite_result(self):
        # Belief division is unvalidated by design: dividing out a larger precision
        # leaves an indefinite result, a legal raw message. ``__sub__`` must not raise.
        a = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 1.0]], potential=[0.0, 0.0])
        b = CanonicalGaussian(precision=[[3.0, 0.0], [0.0, 3.0]], potential=[0.0, 0.0])
        diff = a - b  # precision = -2·I, indefinite
        np.testing.assert_array_equal(diff.precision, [[-2.0, 0.0], [0.0, -2.0]])

    def test_sub_rejects_shape_mismatch(self):
        a = CanonicalGaussian(precision=[[1.0]], potential=[0.0])
        b = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 1.0]], potential=[0.0, 0.0])
        with pytest.raises(ValueError, match="shape"):
            a - b


# --- Marginalize (Schur complement vs. a literal dense slice) -----------------


class TestMarginalize:
    @pytest.mark.parametrize(
        ("n", "over"),
        [
            (2, [1]),
            (3, [0]),
            (3, [1]),
            (3, [0, 2]),
            (4, [1, 3]),
            (5, [0, 2, 4]),
        ],
    )
    def test_matches_dense_reference(self, n, over):
        # The dense reference does NOT use the Schur complement at all: the
        # marginal of a subset of jointly-Gaussian variables is just the
        # corresponding sub-vector/sub-matrix of (mean, cov) directly. That's
        # a completely independent code path from the canonical-form math.
        rng = np.random.default_rng(3)
        mean, cov, precision, potential = _random_system(rng, n)
        keep = sorted(set(range(n)) - set(over))

        joint = CanonicalGaussian(precision, potential)
        out_mean, out_cov = joint.marginalize(over).to_moment()

        np.testing.assert_allclose(out_mean, mean[keep], atol=1e-7)
        np.testing.assert_allclose(out_cov, cov[np.ix_(keep, keep)], atol=1e-7)

    def test_keeps_ascending_order_regardless_of_over_order(self):
        rng = np.random.default_rng(4)
        mean, _cov, precision, potential = _random_system(rng, 4)
        # over given out of order / with the kept indices interleaved.
        joint = CanonicalGaussian(precision, potential)
        out_mean, _ = joint.marginalize([3, 0]).to_moment()
        np.testing.assert_allclose(out_mean, mean[[1, 2]], atol=1e-7)

    def test_marginalize_rejects_singular_eliminated_block(self):
        # precision's [1,1] block (the one being eliminated) is singular.
        precision = [[2.0, 0.0], [0.0, 0.0]]
        joint = CanonicalGaussian(precision=precision, potential=[1.0, 0.0])
        with pytest.raises(ValueError, match="positive-definite"):
            joint.marginalize([1])


# --- JAX pytree / jit / vmap / grad smoke tests --------------------------------


class TestPytreeTransforms:
    def test_flattens_to_two_leaves(self):
        m = CanonicalGaussian(**_valid_kwargs())
        assert len(jax.tree_util.tree_leaves(m)) == 2

    def test_round_trips_flatten_unflatten(self):
        m = CanonicalGaussian(**_valid_kwargs())
        leaves, treedef = jax.tree_util.tree_flatten(m)
        restored = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(restored, CanonicalGaussian)
        np.testing.assert_array_equal(restored.precision, m.precision)
        np.testing.assert_array_equal(restored.potential, m.potential)

    def test_unflatten_does_not_revalidate(self):
        # JAX rebuilds from leaves under jit/vmap/grad, where leaves are
        # tracers; an asymmetric precision (which __init__ would reject) must
        # pass straight through unflatten.
        asymmetric = jnp.array([[1.0, 0.9], [0.2, 1.0]])
        treedef = jax.tree_util.tree_structure(CanonicalGaussian(**_valid_kwargs()))
        rebuilt = jax.tree_util.tree_unflatten(treedef, [asymmetric, jnp.zeros(2)])
        np.testing.assert_array_equal(rebuilt.precision, asymmetric)

    def test_vmap_maps_over_a_batch_of_messages(self):
        m1 = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 1.0]], potential=[1.0, 0.0])
        m2 = CanonicalGaussian(precision=[[2.0, 0.0], [0.0, 2.0]], potential=[0.0, 1.0])
        batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), m1, m2)
        potentials = jax.vmap(lambda m: m.potential)(batch)
        np.testing.assert_array_equal(potentials, [[1.0, 0.0], [0.0, 1.0]])

    def test_jit_add_agrees_with_eager(self):
        a = CanonicalGaussian(precision=[[1.0, 0.0], [0.0, 2.0]], potential=[1.0, 0.0])
        b = CanonicalGaussian(precision=[[3.0, 0.0], [0.0, 1.0]], potential=[0.0, 2.0])

        def added_potential(h1, h2):
            ga = CanonicalGaussian(a.precision, h1)
            gb = CanonicalGaussian(b.precision, h2)
            return (ga + gb).potential

        eager = (a + b).potential
        jitted = jax.jit(added_potential)(a.potential, b.potential)
        np.testing.assert_allclose(jitted, eager, atol=1e-12)

    def test_grad_through_add_and_to_moment(self):
        base_precision = jnp.array([[2.0, 0.0], [0.0, 2.0]])

        def mean0_after_add(h1, h2):
            a = CanonicalGaussian(base_precision, h1)
            b = CanonicalGaussian(base_precision, h2)
            mean, _ = (a + b).to_moment()
            return mean[0]

        grad_h1, grad_h2 = jax.grad(mean0_after_add, argnums=(0, 1))(
            jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
        )
        assert bool(jnp.all(jnp.isfinite(grad_h1)))
        assert bool(jnp.all(jnp.isfinite(grad_h2)))

    def test_jit_marginalize_agrees_with_eager(self):
        rng = np.random.default_rng(5)
        _, _, precision, potential = _random_system(rng, 3)
        joint = CanonicalGaussian(precision, potential)

        def marginalized_potential(h):
            return CanonicalGaussian(precision, h).marginalize([1]).potential

        eager = joint.marginalize([1]).potential
        jitted = jax.jit(marginalized_potential)(joint.potential)
        np.testing.assert_allclose(jitted, eager, atol=1e-10)

    def test_grad_through_marginalize(self):
        rng = np.random.default_rng(6)
        _, _, precision, potential = _random_system(rng, 3)

        def marginal_mean0(h):
            mean, _ = CanonicalGaussian(precision, h).marginalize([1]).to_moment()
            return mean[0]

        grad = jax.grad(marginal_mean0)(jnp.asarray(potential))
        assert grad.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(grad)))
