"""
Script: conservative.py
Objective: Advance a soil column with one implicit conservative step per forcing interval and separate ET sinks.
Author: Yi Yu (with assistance from Codex and Claude)
Created: 2026-10-18
Last updated: 2026-12-09
Inputs: Validated float64 column properties, forcing and fixed closure settings.
Outputs: States, interval budgets, interface fluxes, exposure durations and final state.
Usage: Called by solver.py directly or compiled by accelerated.py.
Dependencies: numpy; optional numba
"""
import numpy as np

try:
    from numba.extending import register_jitable
except ImportError:
    # The interpreted backend needs no compiler; the helpers stay plain Python.
    def register_jitable(function):
        return function

# Largest admissible equation residual of an accepted step, in mm of water.
RESIDUAL_TOLERANCE = 1e-9
# Residual evaluations allowed for one Newton solve, including rejected trials.
MAX_EVALUATIONS = 50
# Smallest Newton damping factor before a solve is declared unsuccessful.
MIN_DAMPING = 1. / 1024.
# A forcing interval can be refined down to this many equal steps.
MAX_REFINEMENT = 1024


@register_jitable
def step_system(z, full, start, h, rain, evap, trans, capacity, por, bcoef, ks,
                thick, dry, roots, diff, upstream, slope, dhigh, rho, theta, gain, uptake,
                transfer, residual, lower, diagonal, upper):
    """Residual and tridiagonal Jacobian of one implicit step; volumes in mm.

    ``z[j]`` is the water layer j would hold at the end of the step before it
    passes saturation excess downward. A layer flagged in ``full`` stores its
    capacity, uses its saturated coefficients and passes ``z[j] - capacity[j]``
    to the next layer. An unflagged layer stores ``z[j]``; its rate laws are
    continued smoothly above capacity, which only intermediate iterates use.
    Every rate uses the end-of-step storage. ``rain``, ``evap`` and ``trans``
    are step totals, and ``rho = h / tau`` scales the supply limits that relax
    storage towards its threshold. With ``upstream`` the diffusive exchange
    across an interface uses the diffusivity of the layer the water leaves:
    the upper layer when it is the wetter one, the lower layer otherwise.
    Without it the upper layer sets the diffusivity in both directions. ``lower[j]`` and ``upper[j]`` are the
    derivatives of row j with respect to ``z[j-1]`` and ``z[j+1]``. Returns
    step evaporation and bottom drainage; ``uptake`` and ``transfer`` receive
    layer uptake and hydraulic transfers.
    """
    nl = len(z)
    for j in range(nl):
        if full[j]:
            theta[j] = capacity[j] / thick[j]
            gain[j] = 0.
        elif z[j] >= 0.:
            theta[j] = z[j] / thick[j]
            gain[j] = 1. / thick[j]
        else:
            # A negative trial value holds no water and exerts no rate.
            theta[j] = 0.
            gain[j] = 0.
        residual[j] = z[j] - start[j]
        diagonal[j] = 1.
        lower[j] = 0.
        upper[j] = 0.
    residual[0] -= rain
    # Direct evaporation from the surface layer.
    evaporation = 0.
    if evap > 0. and theta[0] > 0.:
        total = theta[0] + dry[0]
        supply = thick[0] * theta[0] * theta[0] / total * rho
        if supply <= evap:
            evaporation = supply
            diagonal[0] += (thick[0] * rho * theta[0] * (theta[0] + 2. * dry[0])
                            / (total * total) * gain[0])
        else:
            evaporation = evap
    residual[0] += evaporation
    drainage = 0.
    for j in range(nl):
        # Root uptake stops at the extraction threshold.
        uptake[j] = 0.
        demand = trans * roots[j]
        if demand > 0.:
            supply = thick[j] * max(theta[j] - dry[j], 0.) * rho
            if supply <= demand:
                uptake[j] = supply
                if theta[j] > dry[j]:
                    diagonal[j] += thick[j] * rho * gain[j]
            else:
                uptake[j] = demand
        residual[j] += uptake[j]
        # K = Ksat S^(2b+3) and D = diff Ksat S^(b+2) share one power.
        saturation = theta[j] / por[j]
        power = saturation ** (bcoef[j] + 1.)
        cond = ks[j] * power * power * saturation
        dcond = ks[j] * (2. * bcoef[j] + 3.) * power * power / por[j]
        if j < nl - 1:
            distance = .5 * (thick[j] + thick[j+1])
            gradient = theta[j] - theta[j+1]
            if upstream and gradient < 0.:
                # Upward diffusion is supplied by the wetter lower layer, so its
                # diffusivity sets the exchange; conductivity stays with the
                # upper layer, which is the source of the gravity flux.
                below = theta[j+1] / por[j+1]
                power_below = below ** (bcoef[j+1] + 1.)
                diffus = diff * ks[j+1] * power_below * below
                ddiffus = diff * ks[j+1] * (bcoef[j+1] + 2.) * power_below / por[j+1]
                own = h * (dcond + diffus / distance) * gain[j]
                other = h * (ddiffus * gradient - diffus) / distance * gain[j+1]
            else:
                # Downward diffusion, and every exchange under the upper-layer
                # law, uses the coefficients of the upper layer.
                diffus = diff * ks[j] * power * saturation
                ddiffus = diff * ks[j] * (bcoef[j] + 2.) * power / por[j]
                own = h * (dcond + (ddiffus * gradient + diffus) / distance) * gain[j]
                other = -h * diffus / distance * gain[j+1]
            flux = h * (cond + diffus / distance * gradient)
            transfer[j] = flux
            residual[j] += flux
            residual[j+1] -= flux
            diagonal[j] += own
            upper[j] += other
            lower[j+1] -= own
            diagonal[j+1] -= other
            # Saturation excess enters the next layer within the same step.
            if full[j]:
                residual[j+1] -= z[j] - capacity[j]
                lower[j+1] -= 1.
        else:
            rate = slope * cond
            if rate <= dhigh:
                drainage = h * rate
                diagonal[j] += h * slope * dcond * gain[j]
            else:
                drainage = h * dhigh
            residual[j] += drainage
    return evaporation, drainage


@register_jitable
def solve_tridiagonal(lower, diagonal, upper, rhs, scratch, solution):
    """Thomas elimination; False reports a vanishing or non-finite pivot."""
    n = len(rhs)
    pivot = diagonal[0]
    if not abs(pivot) > 1e-12:
        return False
    scratch[0] = upper[0] / pivot
    solution[0] = rhs[0] / pivot
    for j in range(1, n):
        pivot = diagonal[j] - lower[j] * scratch[j-1]
        if not abs(pivot) > 1e-12:
            return False
        scratch[j] = upper[j] / pivot
        solution[j] = (rhs[j] - lower[j] * solution[j-1]) / pivot
    for j in range(n - 2, -1, -1):
        solution[j] -= scratch[j] * solution[j+1]
    return True


@register_jitable
def newton_solve(z, full, start, h, rain, evap, trans, capacity, por, bcoef, ks,
                 thick, dry, roots, diff, upstream, slope, dhigh, rho, theta, gain, uptake,
                 transfer, residual, lower, diagonal, upper, base, direction,
                 scratch):
    """Damped Newton iteration for a fixed set of saturated layers.

    The iteration continues from the values in ``z``. A trial point is kept
    only when it reduces the largest equation residual. Returns success, step
    evaporation and bottom drainage; ``uptake`` and ``transfer`` then hold the
    fluxes at the solution.
    """
    nl = len(z)
    trial = False
    damping = 1.
    reference = 0.
    for _ in range(MAX_EVALUATIONS):
        evaporation, drainage = step_system(
            z, full, start, h, rain, evap, trans, capacity, por, bcoef, ks, thick,
            dry, roots, diff, upstream, slope, dhigh, rho, theta, gain, uptake, transfer,
            residual, lower, diagonal, upper)
        error = 0.
        finite = True
        for j in range(nl):
            value = abs(residual[j])
            if not np.isfinite(value):
                finite = False
            elif value > error:
                error = value
        if finite and error < RESIDUAL_TOLERANCE:
            return True, evaporation, drainage
        if trial and not (finite and error < reference * (1. - 1e-4 * damping)):
            # Shorten the rejected Newton step from the last accepted point.
            damping *= .5
            if damping < MIN_DAMPING:
                return False, 0., 0.
            for j in range(nl):
                z[j] = base[j] - damping * direction[j]
            continue
        if not finite or not solve_tridiagonal(lower, diagonal, upper, residual,
                                               scratch, direction):
            return False, 0., 0.
        for j in range(nl):
            if not np.isfinite(direction[j]):
                return False, 0., 0.
            base[j] = z[j]
            z[j] = base[j] - direction[j]
        reference = error
        damping = 1.
        trial = True
    return False, 0., 0.


@register_jitable
def implicit_step(start, h, rain, evap, trans, capacity, por, bcoef, ks, thick,
                  dry, roots, diff, upstream, slope, dhigh, tau, z, full, theta, gain,
                  uptake, transfer, residual, lower, diagonal, upper, base,
                  direction, scratch):
    """Solve one backward-Euler step with storage limited by pore capacity.

    The step starts from the beginning-of-step storage with no saturated
    layer. After each Newton solve, a layer that ends above capacity is
    flagged as saturated, a flagged layer with negative excess is released,
    and the solve is repeated until the flags agree with the solution.
    Returns success, step evaporation and bottom drainage.
    """
    nl = len(start)
    rho = h / tau
    for j in range(nl):
        z[j] = start[j]
        full[j] = False
    for _ in range(2 * nl + 4):
        solved, evaporation, drainage = newton_solve(
            z, full, start, h, rain, evap, trans, capacity, por, bcoef, ks, thick,
            dry, roots, diff, upstream, slope, dhigh, rho, theta, gain, uptake, transfer,
            residual, lower, diagonal, upper, base, direction, scratch)
        if not solved:
            return False, 0., 0.
        changed = False
        for j in range(nl):
            if full[j]:
                if z[j] < capacity[j] - RESIDUAL_TOLERANCE:
                    full[j] = False
                    changed = True
            elif z[j] > capacity[j] + RESIDUAL_TOLERANCE:
                full[j] = True
                changed = True
        if not changed:
            return True, evaporation, drainage
    return False, 0., 0.


def column_kernel(rain, et, tr, theta, por, wp, bcoef, ks, thick, dry, wet,
                  roots, diff, upstream, dt, slope, dhigh, tau, end):
    """Finite volumes; interface flux positive downward, all budget volumes in mm.

    Each forcing interval (one day in workflows) is advanced by one implicit
    backward-Euler step: hydraulic rates, extraction limits and saturation
    excess all use the end-of-step storage, and the coupled layer balances are
    solved together. Conductivity at an interface is that of the upper layer.
    Diffusivity is that of the layer the diffusive flux leaves when
    ``upstream`` is set, and that of the upper layer otherwise (the law of
    formulations up to v4). An interval is divided into equal shorter implicit steps
    only when the iteration fails, and the step count is reported. Storage is
    updated from the accepted fluxes, so every reported transfer appears with
    equal magnitude in both neighbouring layers.
    """
    nt, nl = len(rain), len(theta)
    ns = min(2, nl)
    count = 14 + nl - 1 + 4 * nl + ns
    states = np.zeros((nt, nl))
    budgets = np.full((nt, count), np.nan)
    valid = np.zeros(nt, dtype=np.bool_)
    capacity = por * thick
    theta = theta.copy()
    water = np.zeros(nl)
    before = np.zeros(nl)
    change = np.zeros(nl)
    uptake = np.zeros(nl)
    transfer = np.zeros(max(1, nl-1))
    z = np.zeros(nl)
    full = np.zeros(nl, dtype=np.bool_)
    state = np.zeros(nl)
    gain = np.zeros(nl)
    residual = np.zeros(nl)
    lower = np.zeros(nl)
    diagonal = np.zeros(nl)
    upper = np.zeros(nl)
    base = np.zeros(nl)
    direction = np.zeros(nl)
    scratch = np.zeros(nl)
    for t in range(nt):
        states[t] = theta
        if not (np.isfinite(rain[t]) and np.isfinite(et[t]) and np.isfinite(tr[t])):
            continue
        valid[t] = True
        p = max(0., rain[t])
        demand = max(0., et[t])
        trans = min(max(0., tr[t]), demand)
        evap = demand - trans
        for j in range(nl):
            water[j] = theta[j] * thick[j]
            before[j] = water[j]
        qsum = np.zeros(max(0, nl-1))
        tsum = np.zeros(nl)
        below_wp = np.zeros(nl)
        below_dry = np.zeros(nl)
        above_wet = np.zeros(ns)
        esum, drainage, overflow, steps = 0., 0., 0., 0.
        # Step sizes are binary fractions of the interval, so they sum exactly.
        left = MAX_REFINEMENT
        size = MAX_REFINEMENT
        while left > 0:
            h = dt * size / MAX_REFINEMENT
            solved, e, drain = implicit_step(
                water, h, p * h, evap * h, trans * h, capacity, por, bcoef, ks,
                thick, dry, roots, diff, upstream, slope, dhigh, tau, z, full, state, gain,
                uptake, transfer, residual, lower, diagonal, upper, base,
                direction, scratch)
            if not solved:
                if size == 1:
                    raise ValueError("Implicit soil-water step failed at the smallest step")
                size //= 2
                continue
            for j in range(nl):
                if theta[j] < wp[j]:
                    below_wp[j] += h
                if theta[j] < dry[j]:
                    below_dry[j] += h
            for j in range(ns):
                if theta[j] > wet[j]:
                    above_wet[j] += h
            # Apply the accepted fluxes once; this closes each layer balance.
            water[0] += p * h - e
            water[-1] -= drain
            for j in range(nl):
                water[j] -= uptake[j]
                tsum[j] += uptake[j]
            for j in range(nl-1):
                water[j] -= transfer[j]
                water[j+1] += transfer[j]
                qsum[j] += transfer[j]
            # Saturation overflow is an explicit transfer, never discarded storage.
            for j in range(nl):
                excess = max(0., water[j] - capacity[j])
                water[j] -= excess
                if j < nl-1:
                    water[j+1] += excess
                    qsum[j] += excess
                else:
                    overflow += excess
                if water[j] < -1e-7:
                    raise ValueError("Negative storage after the implicit update")
                # At most the solver tolerance; no WP/reference restoration.
                water[j] = max(0., water[j])
                theta[j] = min(water[j] / thick[j], por[j])
            esum += e
            drainage += drain
            steps += 1.
            left -= size
            size = min(2 * size, MAX_REFINEMENT)
            while size > left and size > 1:
                size //= 2
        if end:
            states[t] = theta
        for j in range(nl):
            change[j] = theta[j] * thick[j] - before[j]
        total_t = np.sum(tsum)
        budgets[t, :14] = np.array([p*dt, esum+total_t, esum, total_t,
            evap*dt, trans*dt, evap*dt-esum, trans*dt-total_t,
            drainage, overflow, 0., np.sum(change),
            np.sum(change)-(p*dt-esum-total_t-drainage-overflow), steps])
        offset = 14
        budgets[t, offset:offset+nl-1] = qsum
        offset += nl-1
        budgets[t, offset:offset+nl] = tsum
        offset += nl
        for j in range(nl):
            incoming = p*dt if j == 0 else qsum[j-1]
            outgoing = drainage+overflow if j == nl-1 else qsum[j]
            budgets[t, offset+j] = change[j] - (incoming-outgoing-tsum[j]-(esum if j == 0 else 0.))
        offset += nl
        budgets[t, offset:offset+nl] = below_wp
        offset += nl
        budgets[t, offset:offset+nl] = below_dry
        budgets[t, offset+nl:offset+nl+ns] = above_wet
    return states, budgets, valid, theta
