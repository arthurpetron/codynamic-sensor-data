"""
codynamic_sensor_data.core.lie_groups
======================================

Concrete :class:`Manifold` implementations for :math:`SO(3)` and
:math:`SE(3)` --- rotation and rigid-body transform groups.

Conventions
-----------

* **Body frame (left-trivialized).**
  :math:`\\exp_p(\\xi) = p \\cdot \\exp_e(\\xi)`,
  :math:`\\log_p(q) = \\log_e(p^{-1} q)`.
  This is the convention where tangent vectors live in the body frame
  attached to the operating point. The opposite (spatial / right-
  trivialized) convention can be obtained by transposing rotations and
  swapping ``log`` arguments.
* **rho-first SE(3) tangent.**
  :math:`\\xi = (\\rho, \\omega) \\in \\mathbb{R}^6` with translation
  :math:`\\rho` in the first three components and rotation
  :math:`\\omega` in the last three. Matches Barfoot's *State Estimation
  for Robotics*. The other common convention (omega-first) is a
  permutation; if you need it, post-multiply your tangent vectors by
  the appropriate :math:`6\\times 6` swap matrix.
* **Numerical thresholds.**
  Small-angle Taylor expansions kick in below
  :math:`\\theta < 10^{-8}` to avoid the :math:`0/0` form of Rodrigues
  and the Jacobians. The angle :math:`\\theta = \\pi` is handled via the
  eigenvector method.

Public surface
--------------

- :func:`skew`, :func:`vee` --- the so(3) hat / vee maps.
- :class:`SO3` --- :math:`SO(3)` as a :class:`Manifold` instance.
- :class:`SE3` --- :math:`SE(3)` as a :class:`Manifold` instance.

References
----------

Barfoot, *State Estimation for Robotics*, 2024.
Sola, *A micro Lie theory for state estimation in robotics*, 2018.
"""

from __future__ import annotations

import numpy as np

__all__ = ["skew", "vee", "SO3", "SE3"]


_SMALL_ANGLE = 1e-8
_NEAR_PI = 1e-6


def skew(omega: np.ndarray) -> np.ndarray:
    """
    Skew-symmetric matrix :math:`[\\omega]_\\times` of a 3-vector.

    .. math::

        [\\omega]_\\times = \\begin{bmatrix}
        0 & -\\omega_3 & \\omega_2 \\\\
        \\omega_3 & 0 & -\\omega_1 \\\\
        -\\omega_2 & \\omega_1 & 0
        \\end{bmatrix}.
    """
    if omega.shape != (3,):
        raise ValueError(f"skew expects shape (3,), got {omega.shape}")
    w1, w2, w3 = omega
    return np.array(
        [
            [0.0, -w3, w2],
            [w3, 0.0, -w1],
            [-w2, w1, 0.0],
        ]
    )


def vee(K: np.ndarray) -> np.ndarray:
    """
    Inverse of :func:`skew`. Extract the 3-vector from a skew-symmetric
    :math:`3 \\times 3` matrix. Antisymmetry is *not* enforced --- the
    vee map reads the three independent components.
    """
    if K.shape != (3, 3):
        raise ValueError(f"vee expects shape (3,3), got {K.shape}")
    return np.array([K[2, 1], K[0, 2], K[1, 0]])


# --------------------------------------------------------------------- SO(3)


class SO3:
    """
    The rotation group :math:`SO(3)` represented as :math:`3\\times 3`
    matrices.

    Implements the :class:`Manifold` protocol with tangent space
    :math:`\\mathbb{R}^3` (axis-angle). ``exp`` and ``log`` use the
    body-frame convention.
    """

    @staticmethod
    def identity() -> np.ndarray:
        return np.eye(3)

    @staticmethod
    def from_matrix(R: np.ndarray) -> np.ndarray:
        """Validate ``R`` is approximately a rotation and return it.

        Soft check: orthogonality and unit determinant within a loose
        tolerance. Hard projection (SVD round-trip) is the caller's
        responsibility if their input is noisy."""
        if R.shape != (3, 3):
            raise ValueError(f"SO3 expects (3,3), got {R.shape}")
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise ValueError("SO3 input is not orthogonal")
        if not np.isclose(np.linalg.det(R), 1.0, atol=1e-6):
            raise ValueError("SO3 input does not have det = +1")
        return R

    # --- exp / log on the group ------------------------------------------

    @staticmethod
    def exp_e(omega: np.ndarray) -> np.ndarray:
        """
        Exponential map at the identity: :math:`\\exp_e : \\mathbb{R}^3
        \\to SO(3)`.

        Implements Rodrigues' formula
        :math:`\\exp(K) = I + \\frac{\\sin\\theta}{\\theta} K
        + \\frac{1-\\cos\\theta}{\\theta^2} K^2` with a Taylor fallback
        for :math:`\\theta < 10^{-8}`.
        """
        theta = float(np.linalg.norm(omega))
        K = skew(omega)
        if theta < _SMALL_ANGLE:
            # Taylor: I + K + K^2/2 (good to O(theta^3)).
            return np.eye(3) + K + 0.5 * K @ K
        s = np.sin(theta) / theta
        c = (1.0 - np.cos(theta)) / (theta * theta)
        return np.eye(3) + s * K + c * K @ K

    @staticmethod
    def log_e(R: np.ndarray) -> np.ndarray:
        """
        Logarithm at the identity: :math:`\\log_e : SO(3) \\to \\mathbb{R}^3`.

        Branch cuts:

        * :math:`\\theta = 0`: ``vee(0.5 (R - R^T))`` (first-order).
        * :math:`\\theta = \\pi`: eigenvector of :math:`R` with eigenvalue
          :math:`+1`, sign-fixed by inspection of :math:`(R + I)`.
        * Otherwise: the standard formula
          :math:`\\frac{\\theta}{2 \\sin\\theta}\\, (R - R^T)^\\vee`.
        """
        cos_theta = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
        theta = float(np.arccos(cos_theta))
        if theta < _SMALL_ANGLE:
            return vee(0.5 * (R - R.T))
        if abs(theta - np.pi) < _NEAR_PI:
            # Near pi: sin(theta) ~ 0 so the standard formula is unstable.
            # Use M = (R + I)/2; M = a a^T where a is the rotation axis.
            M = 0.5 * (R + np.eye(3))
            # Pick the column of M with largest norm to get a numerically
            # stable axis estimate.
            norms = np.linalg.norm(M, axis=0)
            j = int(np.argmax(norms))
            axis = M[:, j] / max(norms[j], _SMALL_ANGLE)
            # Fix sign so that exp(theta * axis) ~ R; check trace residual.
            R_test = SO3.exp_e(theta * axis)
            if np.linalg.norm(R_test - R) > np.linalg.norm(
                SO3.exp_e(-theta * axis) - R
            ):
                axis = -axis
            return theta * axis
        return (theta / (2.0 * np.sin(theta))) * vee(R - R.T)

    # --- Manifold protocol -----------------------------------------------

    def exp(self, base: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        """:math:`\\exp_p(\\xi) = p \\cdot \\exp_e(\\xi)` (body frame)."""
        return base @ SO3.exp_e(tangent)

    def log(self, base: np.ndarray, target: np.ndarray) -> np.ndarray:
        """:math:`\\log_p(q) = \\log_e(p^{-1} q)`."""
        return SO3.log_e(base.T @ target)

    def dim(self) -> int:
        return 3

    # --- group operations ------------------------------------------------

    @staticmethod
    def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def inverse(R: np.ndarray) -> np.ndarray:
        return R.T

    @staticmethod
    def adjoint(R: np.ndarray) -> np.ndarray:
        """:math:`\\mathrm{Ad}_R = R` for :math:`SO(3)`.

        Acts on tangent vectors by conjugation:
        :math:`R \\,\\mathrm{skew}(\\omega)\\, R^T = \\mathrm{skew}(R\\omega)`."""
        return R

    # --- Jacobians of exp on so(3) ---------------------------------------

    @staticmethod
    def left_jacobian(omega: np.ndarray) -> np.ndarray:
        """
        Left Jacobian of the exponential map.

        .. math::

            J_l(\\omega) = I + \\frac{1-\\cos\\theta}{\\theta^2} K
            + \\frac{\\theta - \\sin\\theta}{\\theta^3} K^2.

        Used in the SE(3) exponential and in covariance propagation on
        the manifold.
        """
        theta = float(np.linalg.norm(omega))
        K = skew(omega)
        if theta < _SMALL_ANGLE:
            return np.eye(3) + 0.5 * K + (1.0 / 6.0) * K @ K
        a = (1.0 - np.cos(theta)) / (theta * theta)
        b = (theta - np.sin(theta)) / (theta**3)
        return np.eye(3) + a * K + b * K @ K

    @staticmethod
    def left_jacobian_inv(omega: np.ndarray) -> np.ndarray:
        """
        Inverse left Jacobian.

        .. math::

            J_l^{-1}(\\omega) = I - \\frac{1}{2} K
            + \\Bigl(\\frac{1}{\\theta^2}
              - \\frac{1+\\cos\\theta}{2\\theta\\sin\\theta}\\Bigr) K^2.
        """
        theta = float(np.linalg.norm(omega))
        K = skew(omega)
        if theta < _SMALL_ANGLE:
            return np.eye(3) - 0.5 * K + (1.0 / 12.0) * K @ K
        cot_half = 1.0 / np.tan(theta / 2.0)
        c = (1.0 / (theta * theta)) - 0.5 * cot_half / theta
        return np.eye(3) - 0.5 * K + c * K @ K


# --------------------------------------------------------------------- SE(3)


class SE3:
    """
    The rigid-body transform group :math:`SE(3)` represented as
    :math:`4\\times 4` homogeneous matrices.

    Tangent vectors are :math:`\\xi = (\\rho, \\omega) \\in \\mathbb{R}^6`
    in **rho-first** convention (translation first, rotation second).
    The exponential map is

    .. math::

        \\exp\\!\\begin{pmatrix}\\rho \\\\ \\omega\\end{pmatrix}
        = \\begin{bmatrix}
        \\exp_e(\\omega) & J_l(\\omega) \\rho \\\\
        0 & 1
        \\end{bmatrix}.
    """

    @staticmethod
    def identity() -> np.ndarray:
        return np.eye(4)

    @staticmethod
    def from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Build a homogeneous matrix from rotation and translation."""
        if R.shape != (3, 3):
            raise ValueError(f"R must be (3,3), got {R.shape}")
        if t.shape != (3,):
            raise ValueError(f"t must be (3,), got {t.shape}")
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    @staticmethod
    def R_of(T: np.ndarray) -> np.ndarray:
        return T[:3, :3]

    @staticmethod
    def t_of(T: np.ndarray) -> np.ndarray:
        return T[:3, 3]

    # --- exp / log on the group ------------------------------------------

    @staticmethod
    def exp_e(xi: np.ndarray) -> np.ndarray:
        """:math:`\\exp_e : \\mathbb{R}^6 \\to SE(3)`. rho-first."""
        if xi.shape != (6,):
            raise ValueError(f"xi must be (6,), got {xi.shape}")
        rho = xi[:3]
        omega = xi[3:]
        R = SO3.exp_e(omega)
        J = SO3.left_jacobian(omega)
        t = J @ rho
        return SE3.from_Rt(R, t)

    @staticmethod
    def log_e(T: np.ndarray) -> np.ndarray:
        """:math:`\\log_e : SE(3) \\to \\mathbb{R}^6`. rho-first."""
        if T.shape != (4, 4):
            raise ValueError(f"T must be (4,4), got {T.shape}")
        R = SE3.R_of(T)
        t = SE3.t_of(T)
        omega = SO3.log_e(R)
        J_inv = SO3.left_jacobian_inv(omega)
        rho = J_inv @ t
        return np.concatenate([rho, omega])

    # --- Manifold protocol -----------------------------------------------

    def exp(self, base: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        return base @ SE3.exp_e(tangent)

    def log(self, base: np.ndarray, target: np.ndarray) -> np.ndarray:
        base_inv = SE3.inverse(base)
        return SE3.log_e(base_inv @ target)

    def dim(self) -> int:
        return 6

    # --- group operations ------------------------------------------------

    @staticmethod
    def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def inverse(T: np.ndarray) -> np.ndarray:
        R = SE3.R_of(T)
        t = SE3.t_of(T)
        T_inv = np.eye(4)
        T_inv[:3, :3] = R.T
        T_inv[:3, 3] = -R.T @ t
        return T_inv

    @staticmethod
    def adjoint(T: np.ndarray) -> np.ndarray:
        """
        :math:`\\mathrm{Ad}_T` for SE(3) in rho-first convention:

        .. math::

            \\mathrm{Ad}_T = \\begin{bmatrix}
            R & [t]_\\times R \\\\
            0 & R
            \\end{bmatrix}.
        """
        R = SE3.R_of(T)
        t = SE3.t_of(T)
        Ad = np.zeros((6, 6))
        Ad[:3, :3] = R
        Ad[:3, 3:] = skew(t) @ R
        Ad[3:, 3:] = R
        return Ad
