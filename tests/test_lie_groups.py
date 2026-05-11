"""Tests for SO(3) and SE(3) Lie group implementations."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import SE3, SO3, skew, vee


# --- skew / vee ----------------------------------------------------------

def test_skew_is_antisymmetric() -> None:
    rng = np.random.default_rng(0)
    omega = rng.standard_normal(3)
    K = skew(omega)
    assert np.allclose(K, -K.T)


def test_vee_inverts_skew() -> None:
    rng = np.random.default_rng(1)
    for _ in range(10):
        omega = rng.standard_normal(3)
        assert np.allclose(vee(skew(omega)), omega)


def test_skew_axis_in_kernel() -> None:
    """skew(omega) @ omega == 0 (omega lies in the kernel of [omega]_x)."""
    rng = np.random.default_rng(2)
    omega = rng.standard_normal(3)
    assert np.allclose(skew(omega) @ omega, 0.0, atol=1e-12)


# --- SO(3) exp / log -----------------------------------------------------

def test_so3_exp_at_zero_is_identity() -> None:
    assert np.allclose(SO3.exp_e(np.zeros(3)), np.eye(3))


def test_so3_log_exp_roundtrip() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        omega = 2.5 * rng.standard_normal(3)  # generic angle, not near pi
        if np.linalg.norm(omega) > 3.0:
            omega = omega * (3.0 / np.linalg.norm(omega))
        R = SO3.exp_e(omega)
        omega_back = SO3.log_e(R)
        assert np.allclose(omega_back, omega, atol=1e-9), (
            f"omega={omega} omega_back={omega_back}"
        )


def test_so3_exp_log_roundtrip() -> None:
    rng = np.random.default_rng(4)
    so3 = SO3()
    base = SO3.exp_e(0.7 * rng.standard_normal(3))
    target = SO3.exp_e(0.4 * rng.standard_normal(3))
    omega = so3.log(base, target)
    target_back = so3.exp(base, omega)
    assert np.allclose(target_back, target, atol=1e-10)


def test_so3_small_angle_taylor() -> None:
    """For very small omega, exp and log must remain accurate via Taylor."""
    omega = np.array([1e-12, 2e-12, -3e-12])
    R = SO3.exp_e(omega)
    omega_back = SO3.log_e(R)
    assert np.allclose(omega_back, omega, atol=1e-15)


def test_so3_log_at_pi() -> None:
    """A 180-degree rotation about z should round-trip up to sign of axis."""
    axis = np.array([0.0, 0.0, 1.0])
    omega = np.pi * axis
    R = SO3.exp_e(omega)
    # Rotation by pi about z: diag(-1, -1, 1).
    expected = np.diag([-1.0, -1.0, 1.0])
    assert np.allclose(R, expected, atol=1e-12)
    omega_back = SO3.log_e(R)
    # log is ambiguous up to sign at theta=pi; magnitude must match.
    assert np.isclose(np.linalg.norm(omega_back), np.pi)
    # And reapplying exp gives the same R.
    assert np.allclose(SO3.exp_e(omega_back), R, atol=1e-10)


def test_so3_orthogonality_preserved() -> None:
    rng = np.random.default_rng(5)
    for _ in range(10):
        R = SO3.exp_e(rng.standard_normal(3))
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_so3_inverse_is_transpose() -> None:
    rng = np.random.default_rng(6)
    R = SO3.exp_e(rng.standard_normal(3))
    assert np.allclose(SO3.inverse(R), R.T)


def test_so3_compose_associativity() -> None:
    rng = np.random.default_rng(7)
    R1 = SO3.exp_e(rng.standard_normal(3))
    R2 = SO3.exp_e(rng.standard_normal(3))
    R3 = SO3.exp_e(rng.standard_normal(3))
    a = SO3.compose(SO3.compose(R1, R2), R3)
    b = SO3.compose(R1, SO3.compose(R2, R3))
    assert np.allclose(a, b)


def test_so3_manifold_protocol_roundtrips() -> None:
    so3 = SO3()
    rng = np.random.default_rng(8)
    base = SO3.exp_e(0.5 * rng.standard_normal(3))
    v = 0.3 * rng.standard_normal(3)
    target = so3.exp(base, v)
    v_back = so3.log(base, target)
    assert np.allclose(v_back, v, atol=1e-10)


def test_so3_dim() -> None:
    assert SO3().dim() == 3


def test_so3_left_jacobian_at_zero_is_identity() -> None:
    assert np.allclose(SO3.left_jacobian(np.zeros(3)), np.eye(3))
    assert np.allclose(SO3.left_jacobian_inv(np.zeros(3)), np.eye(3))


def test_so3_left_jacobian_inverse() -> None:
    rng = np.random.default_rng(9)
    for _ in range(10):
        omega = 0.5 * rng.standard_normal(3)
        J = SO3.left_jacobian(omega)
        Jinv = SO3.left_jacobian_inv(omega)
        assert np.allclose(J @ Jinv, np.eye(3), atol=1e-9)


def test_so3_adjoint_equals_R() -> None:
    rng = np.random.default_rng(10)
    R = SO3.exp_e(rng.standard_normal(3))
    assert np.allclose(SO3.adjoint(R), R)


# --- SE(3) ---------------------------------------------------------------

def test_se3_exp_at_zero_is_identity() -> None:
    assert np.allclose(SE3.exp_e(np.zeros(6)), np.eye(4))


def test_se3_log_exp_roundtrip() -> None:
    rng = np.random.default_rng(11)
    for _ in range(20):
        xi = 0.3 * rng.standard_normal(6)
        T = SE3.exp_e(xi)
        xi_back = SE3.log_e(T)
        assert np.allclose(xi_back, xi, atol=1e-9), f"xi={xi} xi_back={xi_back}"


def test_se3_exp_pure_translation() -> None:
    rho = np.array([1.0, 2.0, 3.0])
    xi = np.concatenate([rho, np.zeros(3)])
    T = SE3.exp_e(xi)
    expected = np.eye(4)
    expected[:3, 3] = rho
    assert np.allclose(T, expected)


def test_se3_exp_pure_rotation() -> None:
    omega = np.array([0.0, 0.0, np.pi / 2])
    xi = np.concatenate([np.zeros(3), omega])
    T = SE3.exp_e(xi)
    R_expected = SO3.exp_e(omega)
    assert np.allclose(SE3.R_of(T), R_expected)
    assert np.allclose(SE3.t_of(T), 0.0)


def test_se3_inverse() -> None:
    rng = np.random.default_rng(12)
    T = SE3.exp_e(0.4 * rng.standard_normal(6))
    T_inv = SE3.inverse(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-12)
    assert np.allclose(T_inv @ T, np.eye(4), atol=1e-12)


def test_se3_compose_associativity() -> None:
    rng = np.random.default_rng(13)
    T1 = SE3.exp_e(0.3 * rng.standard_normal(6))
    T2 = SE3.exp_e(0.3 * rng.standard_normal(6))
    T3 = SE3.exp_e(0.3 * rng.standard_normal(6))
    a = SE3.compose(SE3.compose(T1, T2), T3)
    b = SE3.compose(T1, SE3.compose(T2, T3))
    assert np.allclose(a, b)


def test_se3_manifold_protocol_roundtrip() -> None:
    se3 = SE3()
    rng = np.random.default_rng(14)
    base = SE3.exp_e(0.3 * rng.standard_normal(6))
    xi = 0.2 * rng.standard_normal(6)
    target = se3.exp(base, xi)
    xi_back = se3.log(base, target)
    assert np.allclose(xi_back, xi, atol=1e-9)


def test_se3_dim() -> None:
    assert SE3().dim() == 6


def test_se3_adjoint_block_structure() -> None:
    """Ad_T = [[R, [t]_x R], [0, R]] in rho-first convention."""
    rng = np.random.default_rng(15)
    T = SE3.exp_e(0.3 * rng.standard_normal(6))
    R = SE3.R_of(T)
    t = SE3.t_of(T)
    Ad = SE3.adjoint(T)
    assert np.allclose(Ad[:3, :3], R)
    assert np.allclose(Ad[3:, 3:], R)
    assert np.allclose(Ad[3:, :3], 0.0)
    assert np.allclose(Ad[:3, 3:], skew(t) @ R)


def test_se3_adjoint_inverse_relation() -> None:
    """Ad_{T^-1} = (Ad_T)^-1."""
    rng = np.random.default_rng(16)
    T = SE3.exp_e(0.3 * rng.standard_normal(6))
    Ad = SE3.adjoint(T)
    Ad_inv = SE3.adjoint(SE3.inverse(T))
    assert np.allclose(Ad @ Ad_inv, np.eye(6), atol=1e-10)
