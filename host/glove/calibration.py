def force_newtons(raw, points):
    """Piecewise-linear interpolation of measured (raw, newtons) pairs, clamped."""
    pts = sorted(points)
    if raw <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if raw <= x1:
            return y0 + (y1 - y0) * (raw - x0) / (x1 - x0)
    return pts[-1][1]
