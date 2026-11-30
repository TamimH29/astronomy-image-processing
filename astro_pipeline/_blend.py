"""Bounded reference fit for compact, otherwise unresolved two-source blends."""
from __future__ import annotations

import math
import numpy as np


def model(p, x, y):
    """Return intensities and analytic derivatives for the 7/9 parameter models."""
    jac = np.zeros((x.size, len(p)), np.float64)
    if len(p) == 7:
        a, cx, cy, sx, sy, theta, b = p
        c, s = math.cos(theta), math.sin(theta)
        dx, dy = x-cx, y-cy
        u, v = c*dx+s*dy, -s*dx+c*dy
        e = np.exp(-.5*((u/sx)**2+(v/sy)**2))
        z = a*e
        jac[:, 0] = e
        jac[:, 1] = z*(u*c/sx**2-v*s/sy**2)
        jac[:, 2] = z*(u*s/sx**2+v*c/sy**2)
        jac[:, 3] = z*u*u/sx**3
        jac[:, 4] = z*v*v/sy**3
        jac[:, 5] = z*u*v*(1/sy**2-1/sx**2)
        value = z+b
    else:
        value = np.full(x.size, p[8], np.float64)
        for j in (0, 4):
            a, cx, cy, sigma = p[j:j+4]
            dx, dy = x-cx, y-cy
            distance = dx*dx+dy*dy
            e = np.exp(-distance/(2*sigma*sigma))
            z = a*e
            value += z
            jac[:, j] = e
            jac[:, j+1] = z*dx/sigma**2
            jac[:, j+2] = z*dy/sigma**2
            jac[:, j+3] = z*distance/sigma**3
    jac[:, -1] = 1
    return value, jac


def fit(data, x, y, initial, noise, width, height, peak):
    """Deterministic bounded LM; nonconvergence rejects a proposed split."""
    p = np.asarray(initial, np.float64).copy()
    lower = np.array([0, -.5, -.5, .7, .7, -math.pi/2, -3*noise] if p.size == 7
                     else [0, -.5, -.5, .7, 0, -.5, -.5, .7, -3*noise])
    upper = np.array([4*peak, width-.5, height-.5, 4, 4, math.pi/2, 3*noise] if p.size == 7
                     else [4*peak, width-.5, height-.5, 4, 4*peak, width-.5, height-.5, 4, 3*noise])
    p = np.clip(p, lower, upper)
    damping = 1e-3
    for _ in range(64):
        predicted, jac = model(p, x, y)
        residual = (predicted-data)/noise
        jac /= noise
        cost = float(residual @ residual)
        normal, gradient = jac.T @ jac, jac.T @ residual
        normal.flat[::p.size+1] += damping*np.maximum(np.diag(normal), 1e-12)
        try:
            step = np.linalg.solve(normal, -gradient)
        except np.linalg.LinAlgError:
            return None
        candidate = np.clip(p+step, lower, upper)
        trial = (model(candidate, x, y)[0]-data)/noise
        trial_cost = float(trial @ trial)
        if not np.isfinite(trial_cost):
            return None
        if trial_cost <= cost:
            p = candidate
            if cost-trial_cost <= 1e-8*(1+cost):
                return p, trial_cost
            damping = max(1e-12, damping*.1)
        else:
            damping = min(1e12, damping*10)
    return None


def propose(residual, valid, parents, parent, window, noise, separation, timings=None):
    """Return local marker indices and fitted global centers, or no refinement."""
    if noise <= 0:
        return None
    sy, sx = window
    y0, y1, x0, x1 = sy.start-2, sy.stop+2, sx.start-2, sx.stop+2
    h, w = residual.shape
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w or max(y1-y0, x1-x0) > 16:
        return None
    region = parents[window] == parent
    yy, xx = np.nonzero(region)
    weights = np.maximum(residual[window][region], 0).astype(np.float64)
    total = weights.sum()
    if len(weights) < 10 or total <= 0:
        return None
    cx, cy = float(xx @ weights/total), float(yy @ weights/total)
    vx, vy = float((xx-cx)**2 @ weights/total), float((yy-cy)**2 @ weights/total)
    cross = float(((xx-cx)*(yy-cy)) @ weights/total)
    spread = math.hypot(vx-vy, 2*cross)
    major, minor = .5*(vx+vy+spread), .5*(vx+vy-spread)
    if major/max(minor, .25) < 1.5:
        return None
    box = np.s_[y0:y1, x0:x1]
    observed = valid[box]
    if np.count_nonzero(observed)*10 < observed.size*9:
        return None
    selected = observed & ((parents[box] == 0) | (parents[box] == parent))
    y, x = np.nonzero(selected)
    if x.size < 32:
        return None
    x, y = x.astype(np.float64), y.astype(np.float64)
    data = residual[box][selected].astype(np.float64)
    own = region
    raw = np.where(own, residual[window], -np.inf)
    py, px = np.unravel_index(np.argmax(raw), raw.shape)
    px, py = px+2, py+2
    peak = float(raw.max())
    initial = [peak, cx+2, cy+2, max(.7, math.sqrt(major)),
               max(.7, math.sqrt(max(minor, 0))), .5*math.atan2(2*cross, vx-vy), 0]
    if timings is not None:
        timings["blend_fit_candidates"] += 1
    single = fit(data, x, y, initial, noise, x1-x0, y1-y0, peak)
    if single is None:
        return None
    positive = data-model(single[0], x, y)[0]
    positive[(x-px)**2+(y-py)**2 < separation**2] = -np.inf
    candidate = int(np.argmax(positive))
    if positive[candidate] < 3*noise:
        return None
    initial = [peak, px, py, min(single[0][3:5]), positive[candidate],
               x[candidate], y[candidate], 2, single[0][-1]]
    pair = fit(data, x, y, initial, noise, x1-x0, y1-y0, peak)
    if pair is None:
        return None
    p, cost = pair
    centers = np.array([[p[1], p[2]], [p[5], p[6]]])
    if (single[1]-cost-2*math.log(data.size) < 10 or cost/(data.size-9) > 2
            or np.min(p[[0, 4]]*math.sqrt(math.pi)*p[[3, 7]]/noise) < 5
            or np.sum((centers[0]-centers[1])**2) < separation**2):
        return None
    centers += [x0, y0]
    indices = np.floor(centers+.5).astype(int)
    if np.sum((indices[0]-indices[1])**2) < separation**2:
        return None
    if any(not (0 <= x < w and 0 <= y < h and valid[y, x] and parents[y, x] == parent)
           for x, y in indices):
        return None
    markers = (indices[:, 1]-sy.start)*region.shape[1]+indices[:, 0]-sx.start
    order = np.argsort(markers)
    components = np.array([[p[0], *centers[0], p[3]], [p[4], *centers[1], p[7]]])
    return markers[order].tolist(), centers[order], components[order]
