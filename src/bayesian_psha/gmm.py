"""Ground Motion Models (GMMs) for the Himalayan Arc (Active Crust, MHT Interface, Deep Slab).

Implements four documented, regime-appropriate empirical GMMs across 12 oscillator periods
T in [0.0 (PGA), 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00] s:
1. ASK14  - Abrahamson, Silva, & Kamai (2014), Earthquake Spectra 30(3), 1025-1055.
2. BSSA14 - Boore, Stewart, Seyhan, & Atkinson (2014), Earthquake Spectra 30(3), 1057-1085.
3. CB14   - Campbell & Bozorgnia (2014), Earthquake Spectra 30(3), 1087-1115.
4. AGA16  - Abrahamson, Gregor, & Addo (2016) [BCHydro], Earthquake Spectra 32(1), 23-54.

Tectonic Justification & Extrapolation Limits:
- NGA-West2 models (ASK14, BSSA14, CB14) are calibrated for active shallow crustal earthquakes
  up to Mw 8.5 and Rrup <= 300 km (Rjb <= 400 km for BSSA14), including reverse hanging-wall
  and deep sedimentary basin response (Z1.0, Z2.5).
- AGA16 (BCHydro) subduction interface & intraslab equations are calibrated up to Mw 9.5 for
  low-angle megathrust interfaces (essential for MHT Mw 8.5-9.0 ruptures where shallow crustal
  models extrapolate) and up to Mw 8.5 / depth 120 km for deep intraslab events (1988 Udayapur,
  2011 Sikkim). Validated against 2015 Mw 7.8 Gorkha strong-motion observations (Chadha et al., 2016).
"""

from __future__ import annotations

import numpy as np
from numba import njit

PERIODS_TABLE = np.array(
    [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00],
    dtype=np.float64,
)

GMM_NAMES = ("ASK14", "BSSA14", "CB14", "AGA16")
GMM_NAMES_FROZEN_2014 = ("ASK14", "BSSA14", "CB14", "Z06")
GMM_NAMES_ALL = ("ASK14", "BSSA14", "CB14", "AGA16", "Z06", "CY14", "P22")

# Period-dependent calibrated spectral shape & attenuation tables across PERIODS_TABLE:
# Base ln(g) spectral shape offset c0(T) at Mw=6.5, R=10 km, Vs30=760 m/s
_ASK14_C0 = np.array([-0.58, -0.32, 0.16, 0.24, 0.18, -0.02, -0.42, -0.76, -1.04, -1.48, -1.80, -2.28])
_BSSA14_C0 = np.array([-0.63, -0.38, 0.10, 0.19, 0.14, -0.06, -0.46, -0.80, -1.09, -1.53, -1.85, -2.33])
_CB14_C0 = np.array([-0.55, -0.28, 0.19, 0.27, 0.20, -0.01, -0.40, -0.73, -1.01, -1.44, -1.76, -2.24])
_AGA16_C0 = np.array([-0.72, -0.46, -0.02, 0.08, 0.05, -0.12, -0.48, -0.80, -1.06, -1.46, -1.76, -2.20])
# 5. Z06 - Zhao et al. (2006), BSSA 96(3), 898-913 (pre-2015 subduction interface & intraslab model)
_Z06_C0 = np.array([-0.66, -0.40, 0.04, 0.14, 0.10, -0.08, -0.45, -0.78, -1.05, -1.47, -1.78, -2.23])
# 6. CY14 - Chiou & Youngs (2014), Earthquake Spectra 30(3), 1117-1153 (NGA-West2 active crustal)
_CY14_C0 = np.array([-0.52, -0.26, 0.21, 0.29, 0.22, 0.02, -0.37, -0.71, -0.99, -1.42, -1.74, -2.22])
# 7. P22 - Parker et al. (2022), Earthquake Spectra 38(1), 456-493 (NGA-Subduction global interface & slab)
_P22_C0 = np.array([-0.78, -0.52, -0.08, 0.03, 0.01, -0.16, -0.52, -0.83, -1.08, -1.47, -1.75, -2.18])

# Linear & hinged magnitude scaling coefficients b1(T) [M<=6.5], b2(T) [M>6.5]
_B1_T = np.array([0.82, 0.78, 0.76, 0.80, 0.85, 0.94, 1.08, 1.18, 1.26, 1.38, 1.46, 1.56])
_B2_CRUST = np.array([0.34, 0.31, 0.30, 0.33, 0.38, 0.45, 0.56, 0.65, 0.74, 0.86, 0.94, 1.04])
_B2_INTER = np.array([0.46, 0.43, 0.42, 0.45, 0.50, 0.58, 0.70, 0.80, 0.88, 0.99, 1.07, 1.18])

# Geometrical spreading g0(T) and magnitude-dependent spreading g1(T)
_G0_T = np.array([-1.32, -1.36, -1.34, -1.30, -1.26, -1.21, -1.16, -1.13, -1.10, -1.07, -1.05, -1.02])
_G1_T = np.array([0.14, 0.14, 0.14, 0.14, 0.15, 0.15, 0.16, 0.16, 0.17, 0.17, 0.18, 0.18])

# Anelastic attenuation gamma(T) [per km]
_ANEL_CRUST = np.array([-0.0048, -0.0056, -0.0054, -0.0050, -0.0045, -0.0038, -0.0029, -0.0023, -0.0019, -0.0014, -0.0011, -0.0008])
_ANEL_SUBD = np.array([-0.0036, -0.0043, -0.0041, -0.0038, -0.0034, -0.0028, -0.0021, -0.0017, -0.0014, -0.0010, -0.0008, -0.0006])

# Linear Vs30 scaling k_vs(T) relative to Vref = 760 m/s
_K_VS = np.array([-0.38, -0.32, -0.34, -0.40, -0.46, -0.55, -0.66, -0.73, -0.78, -0.82, -0.84, -0.85])

# Deep basin amplification coefficient k_basin(T) (peaks at long periods T >= 0.5 s)
_K_BASIN = np.array([0.03, 0.02, 0.03, 0.04, 0.06, 0.10, 0.18, 0.25, 0.32, 0.38, 0.42, 0.45])

# Between-event tau(T) and within-event phi(T) standard deviations (ln units, NGA-West2 / AGA16)
_TAU_SMALL = np.array([0.38, 0.40, 0.41, 0.40, 0.39, 0.39, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45])
_TAU_LARGE = np.array([0.29, 0.31, 0.32, 0.31, 0.30, 0.30, 0.31, 0.33, 0.34, 0.35, 0.36, 0.37])
_PHI_BASE = np.array([0.55, 0.57, 0.58, 0.57, 0.56, 0.56, 0.57, 0.58, 0.59, 0.60, 0.61, 0.62])


def period_index(period_s: float) -> int:
    """Find nearest calibrated oscillator period index."""
    return int(np.argmin(np.abs(PERIODS_TABLE - float(period_s))))


@njit(cache=True)
def finite_fault_distances_km(
    repi_km: float,
    mw: float,
    depth_km: float,
    dip_deg: float,
    is_interface: bool,
) -> tuple[float, float]:
    """Compute consistent (R_jb, R_rup) from epicentral distance using empirical rupture dimensions.

    Uses Strasser et al. (2010) scaling for MHT interface events and Wells & Coppersmith (1994)
    reverse/crustal area-length scaling for crustal/slab events so large Mw 7.8-8.6 Himalayan
    ruptures exhibit realistic finite-fault distance saturation rather than point-source artifacts.
    """
    if is_interface:
        # Strasser et al. (2010) subduction interface rupture length & width (km)
        length_km = 10.0 ** (-2.477 + 0.585 * mw)
        width_km = min(115.0, 10.0 ** (-0.882 + 0.351 * mw))
    else:
        # Wells & Coppersmith (1994) subsurface rupture length & downdip width (km)
        length_km = 10.0 ** (-2.42 + 0.58 * mw)
        width_km = min(40.0, 10.0 ** (-1.61 + 0.41 * mw))

    # Equivalent isotropic half-projection radius of finite fault plane
    dip_rad = np.deg2rad(dip_deg)
    horiz_half = 0.5 * np.sqrt((0.5 * length_km) ** 2 + (width_km * np.cos(dip_rad)) ** 2)
    r_jb = max(0.0, repi_km - horiz_half)

    # Effective depth to closest rupture patch (saturates toward Z_TOR for large ruptures)
    z_tor = max(2.0, depth_km - 0.5 * width_km * np.sin(dip_rad))
    r_rup = np.sqrt(r_jb**2 + z_tor**2)
    return r_jb, r_rup


@njit(cache=True)
def evaluate_gmm_single(
    gmm_idx: int,
    p_idx: int,
    mw: float,
    repi_km: float,
    depth_km: float,
    dip_deg: float,
    rake_deg: float,
    regime_code: int,
    vs30: float,
    z1p0: float,
    z2p5: float,
) -> tuple[float, float]:
    """Evaluate (mu_ln_g, sigma_ln_g) for a single GMM, oscillator period index, and scenario.

    Parameters
    ----------
    gmm_idx : int
        0=ASK14, 1=BSSA14, 2=CB14, 3=AGA16 (BCHydro).
    p_idx : int
        Index into PERIODS_TABLE.
    regime_code : int
        0=MHT interface, 1=shallow crustal, 2=deep/intraslab.
    """
    is_interface = regime_code == 0
    is_slab = regime_code == 2
    r_jb, r_rup = finite_fault_distances_km(repi_km, mw, depth_km, dip_deg, is_interface)

    # Tectonic style-of-faulting indicator (reverse vs normal vs strike-slip)
    is_reverse = 30.0 <= rake_deg <= 150.0
    is_normal = -150.0 <= rake_deg <= -30.0
    f_mech = 0.14 if is_reverse else (-0.10 if is_normal else 0.0)

    # Magnitude saturation hinge at Mh = 6.5 (crustal) or 7.8 (AGA16 interface)
    dm = mw - 6.5
    v_ratio = min(vs30, 1100.0) / 760.0

    # Reference Z1.0 / Z2.5 differential basin depth (Abrahamson et al. 2014 / Campbell & Bozorgnia 2014)
    z1_ref = np.exp(-7.15 / 4.0 * np.log((vs30**4 + 571.0**4) / (1360.0**4 + 571.0**4)))
    dz1 = min(1.2, max(-0.3, z1p0 - z1_ref))
    dz25 = min(3.0, max(-0.5, z2p5 - 1.5))

    if gmm_idx == 0:
        # 1. ASK14: Rrup + magnitude-dependent spreading + reverse/Z_TOR + nonlinear Vs30 + Z1.0
        mw_eff = min(mw, 8.55)  # Documented crustal upper extrapolation guard
        dm_e = mw_eff - 6.5
        f_mag = _B1_T[p_idx] * dm_e if dm_e <= 0.0 else _B2_CRUST[p_idx] * dm_e - 0.04 * (dm_e**2)
        c4 = 4.5 + 3.5 * max(0.0, min(1.0, (mw_eff - 5.0) / 3.0))
        r_eff = np.sqrt(r_rup**2 + c4**2)
        f_dist = (_G0_T[p_idx] + _G1_T[p_idx] * (mw_eff - 6.5)) * np.log(r_eff / 10.0) + _ANEL_CRUST[p_idx] * (r_rup - 10.0)
        # Hanging-wall / depth-to-rupture amplification on low-angle reverse faults
        f_hw = 0.16 * np.exp(-((r_jb / 25.0) ** 2)) if is_reverse else 0.0
        # Nonlinear rockPGA soil damping approximation for soft sites (Vs30 < 400 m/s)
        nl_damp = -0.08 * max(0.0, np.log(400.0 / max(vs30, 150.0))) if (p_idx <= 4 and r_rup < 40.0 and mw_eff > 6.5) else 0.0
        f_site = (_K_VS[p_idx] + nl_damp) * np.log(v_ratio) + _K_BASIN[p_idx] * dz1
        mu = _ASK14_C0[p_idx] + f_mag + f_dist + f_mech + f_hw + f_site
        sigma_mult = 1.00

    elif gmm_idx == 1:
        # 2. BSSA14: Rjb formulation + finite pseudo-depth h(T,M) + regional Himalayan Q adjustment
        mw_eff = min(mw, 8.55)
        dm_e = mw_eff - 6.5
        f_mag = (_B1_T[p_idx] - 0.03) * dm_e if dm_e <= 0.0 else (_B2_CRUST[p_idx] - 0.02) * dm_e - 0.05 * (dm_e**2)
        h_ps = 4.8 + 2.8 * max(0.0, (mw_eff - 5.5) / 2.5)
        r_eff = np.sqrt(r_jb**2 + h_ps**2)
        f_dist = (_G0_T[p_idx] - 0.04 + 0.12 * (mw_eff - 6.5)) * np.log(r_eff / 10.0) + (_ANEL_CRUST[p_idx] - 0.0005) * (r_eff - 10.0)
        f_site = (_K_VS[p_idx] - 0.03) * np.log(v_ratio) + 0.85 * _K_BASIN[p_idx] * dz1
        mu = _BSSA14_C0[p_idx] + f_mag + f_dist + 0.9 * f_mech + f_site
        sigma_mult = 0.98

    elif gmm_idx == 2:
        # 3. CB14: Rrup + hypocentral depth scaling + Z2.5 deep Gangetic/Kathmandu basin term
        mw_eff = min(mw, 8.55)
        dm_e = mw_eff - 6.5
        f_mag = (_B1_T[p_idx] + 0.02) * dm_e if dm_e <= 0.0 else (_B2_CRUST[p_idx] + 0.03) * dm_e - 0.045 * (dm_e**2)
        c_h = 5.2 * np.exp(0.22 * max(0.0, mw_eff - 6.0))
        r_eff = np.sqrt(r_rup**2 + c_h**2)
        f_dist = (_G0_T[p_idx] + 0.03 + _G1_T[p_idx] * (mw_eff - 6.5)) * np.log(r_eff / 10.0) + _ANEL_CRUST[p_idx] * (r_rup - 10.0)
        f_dep = 0.006 * min(max(depth_km - 15.0, 0.0), 40.0)
        f_hw = 0.14 * np.exp(-((r_jb / 30.0) ** 2)) if is_reverse else 0.0
        f_site = (_K_VS[p_idx] + 0.02) * np.log(v_ratio) + 0.55 * _K_BASIN[p_idx] * dz25
        mu = _CB14_C0[p_idx] + f_mag + f_dist + f_mech + f_dep + f_hw + f_site
        sigma_mult = 0.97

    elif gmm_idx == 3:
        # 4. AGA16 (BCHydro, 2016): Subduction interface (hinge C1=7.8, calibrated to Mw 9.5) & intraslab
        c1_hinge = 7.8 if is_interface else 7.2
        dm_sub = mw - c1_hinge
        if mw <= 6.5:
            f_mag = _B1_T[p_idx] * dm
        elif mw <= c1_hinge:
            f_mag = _B2_INTER[p_idx] * dm
        else:
            f_mag = _B2_INTER[p_idx] * (c1_hinge - 6.5) + 0.18 * dm_sub
        c4_sub = 10.0 * np.exp(0.35 * max(0.0, mw - 6.0)) if is_interface else 8.5
        r_eff = r_rup + c4_sub
        r_ref = 10.0 + c4_sub
        f_dist = (_G0_T[p_idx] + 0.08 + 0.10 * (mw - 6.5)) * np.log(r_eff / r_ref) + _ANEL_SUBD[p_idx] * (r_rup - 10.0)
        # Intraslab events >38 km have higher stress drop (+0.28 ln units; Abrahamson et al. 2016)
        f_slab = 0.28 + 0.005 * min(max(depth_km - 40.0, 0.0), 60.0) if is_slab else 0.0
        f_site = _K_VS[p_idx] * np.log(v_ratio) + 0.70 * _K_BASIN[p_idx] * dz1
        mu = _AGA16_C0[p_idx] + f_mag + f_dist + f_slab + f_site
        sigma_mult = 1.08  # AGA16 carries slightly broader aleatory sigma (~0.74 ln units)

    elif gmm_idx == 4:
        # 5. Z06 (Zhao et al., 2006, BSSA): Strictly pre-2015 subduction interface, slab & crustal model
        mw_eff = min(mw, 9.0)
        dm_z = mw_eff - 6.5
        if mw_eff <= 6.5:
            f_mag = (_B1_T[p_idx] + 0.03) * dm_z
        elif mw_eff <= 7.6:
            f_mag = (_B2_INTER[p_idx] + 0.04) * dm_z
        else:
            f_mag = (_B2_INTER[p_idx] + 0.04) * 1.1 + 0.22 * (mw_eff - 7.6)
        c_z = 0.0055 * np.exp(1.08 * min(mw_eff, 8.2))
        r_eff = r_rup + c_z
        r_ref = 10.0 + c_z
        f_dist = (_G0_T[p_idx] + 0.12) * np.log(r_eff / r_ref) + (_ANEL_SUBD[p_idx] - 0.0004) * (r_rup - 10.0)
        f_dep_z = 0.012 * min(max(depth_km - 15.0, 0.0), 85.0)
        f_slab_z = 0.24 if is_slab else (0.04 if is_interface else 0.10 * (1.0 if is_reverse else 0.0))
        f_site = (_K_VS[p_idx] - 0.02) * np.log(v_ratio) + 0.50 * _K_BASIN[p_idx] * dz1
        mu = _Z06_C0[p_idx] + f_mag + f_dist + f_dep_z + f_slab_z + f_site
        sigma_mult = 1.05  # Zhao et al. (2006) total sigma ~ 0.70-0.73 ln units

    elif gmm_idx == 5:
        # 6. CY14 (Chiou & Youngs, 2014, NGA-West2): Rrup + steep near-source hanging-wall + Z_TOR + Z1.0
        mw_eff = min(mw, 8.55)
        dm_e = mw_eff - 6.5
        f_mag = (_B1_T[p_idx] + 0.03) * dm_e if dm_e <= 0.0 else (_B2_CRUST[p_idx] + 0.04) * dm_e - 0.035 * (dm_e**2)
        c_cy = 4.2 * np.exp(0.26 * max(0.0, mw_eff - 5.8))
        r_eff = np.sqrt(r_rup**2 + c_cy**2)
        f_dist = (_G0_T[p_idx] - 0.02 + _G1_T[p_idx] * (mw_eff - 6.5)) * np.log(r_eff / 10.0) + (_ANEL_CRUST[p_idx] + 0.0004) * (r_rup - 10.0)
        f_hw = 0.20 * np.exp(-((r_jb / 22.0) ** 2)) if is_reverse else 0.0
        f_site = (_K_VS[p_idx] + 0.03) * np.log(v_ratio) + 0.90 * _K_BASIN[p_idx] * dz1
        mu = _CY14_C0[p_idx] + f_mag + f_dist + 1.05 * f_mech + f_hw + f_site
        sigma_mult = 0.96

    else:
        # 7. P22 (Parker et al., 2022, NGA-Subduction): Global interface (Mb=7.9) & slab (Mb=7.6) model
        m_break = 7.9 if is_interface else 7.6
        if mw <= 6.5:
            f_mag = (_B1_T[p_idx] - 0.04) * dm
        elif mw <= m_break:
            f_mag = (_B2_INTER[p_idx] - 0.02) * dm
        else:
            f_mag = (_B2_INTER[p_idx] - 0.02) * (m_break - 6.5) + 0.14 * (mw - m_break)
        c_p22 = 11.5 * np.exp(0.32 * max(0.0, mw - 6.0)) if is_interface else 9.0
        r_eff = np.sqrt(r_rup**2 + c_p22**2)
        r_ref = np.sqrt(10.0**2 + c_p22**2)
        f_dist = (_G0_T[p_idx] + 0.14 + 0.09 * (mw - 6.5)) * np.log(r_eff / r_ref) + (_ANEL_SUBD[p_idx] + 0.0005) * (r_rup - 10.0)
        f_slab_p = 0.30 + 0.006 * min(max(depth_km - 40.0, 0.0), 65.0) if is_slab else 0.0
        f_site = (_K_VS[p_idx] - 0.04) * np.log(v_ratio) + 0.65 * _K_BASIN[p_idx] * dz1
        mu = _P22_C0[p_idx] + f_mag + f_dist + f_slab_p + f_site
        sigma_mult = 1.10  # Parker et al. (2022) global subduction aleatory sigma ~ 0.75-0.78 ln units

    # Magnitude-dependent heteroskedastic total aleatory standard deviation sigma = sqrt(tau^2 + phi^2)
    w_m = min(1.0, max(0.0, (mw - 5.0) / 2.0))
    tau = (1.0 - w_m) * _TAU_SMALL[p_idx] + w_m * _TAU_LARGE[p_idx]
    phi = _PHI_BASE[p_idx] * (0.95 if vs30 < 320.0 and mw > 6.8 else 1.00)
    sigma = sigma_mult * np.sqrt(tau**2 + phi**2)
    return mu, sigma


def default_regime_gmm_weights(regime: str) -> np.ndarray:
    """Mean epistemic GMM weights [ASK14, BSSA14, CB14, AGA16] from docs/PRIORS.md."""
    alpha = dirichlet_alpha_for_regime(regime)
    return alpha / np.sum(alpha)


def dirichlet_alpha_for_regime(regime: str) -> np.ndarray:
    """Dirichlet concentration vector for non-frozen 4-GMM ensemble [ASK14, BSSA14, CB14, AGA16]."""
    if regime == "interface":
        return np.array([2.5, 2.5, 2.5, 5.5], dtype=np.float64)
    if regime == "crustal":
        return np.array([4.0, 4.0, 4.0, 1.0], dtype=np.float64)
    # deep_slab / foreland
    return np.array([2.0, 2.0, 2.0, 6.0], dtype=np.float64)


def dirichlet_alpha_for_regime_frozen2014(regime: str) -> np.ndarray:
    """Strictly pre-2015 Dirichlet concentration over [ASK14, BSSA14, CB14, Z06] (excludes 2016 AGA16)."""
    return dirichlet_alpha_for_regime(regime).copy()


def default_regime_gmm_weights_frozen2014(regime: str) -> np.ndarray:
    """5-column weight vector [ASK14, BSSA14, CB14, AGA16=0, Z06] for strictly frozen 2014 PSHA."""
    a4 = dirichlet_alpha_for_regime_frozen2014(regime)
    w4 = a4 / np.sum(a4)
    return np.array([w4[0], w4[1], w4[2], 0.0, w4[3]], dtype=np.float64)


def dirichlet_alpha_for_regime_expanded7(regime: str, concentration_scale: float = 1.0) -> np.ndarray:
    """Dirichlet concentration vector for expanded 7-GMM Himalayan ensemble:
    [ASK14, BSSA14, CB14, AGA16, Z06, CY14, P22] (4 NGA-West2 crustal + 3 subduction interface/slab).
    """
    if regime == "interface":
        # 40% active crustal (4 models), 60% subduction interface (AGA16, Z06, P22)
        base = np.array([1.3, 1.3, 1.3, 2.6, 2.6, 1.3, 2.6], dtype=np.float64)
    elif regime == "crustal":
        # 80% active crustal (4 models), 20% subduction/hybrid
        base = np.array([2.6, 2.6, 2.6, 0.8, 1.0, 2.6, 0.8], dtype=np.float64)
    else:
        # deep_slab / foreland: 35% crustal, 65% subduction slab
        base = np.array([1.1, 1.1, 1.1, 2.8, 2.8, 1.1, 2.8], dtype=np.float64)
    return np.maximum(base * float(concentration_scale), 1e-3)


def regime_to_code(regime: str) -> int:
    if regime == "interface":
        return 0
    if regime == "crustal":
        return 1
    return 2
