class Solution:
    def minRecSize(self, lines: list[list[int]]) -> float:
        limits = {}
        for slope, intercept in lines:
            lo, hi = limits.get(slope, (intercept, intercept))
            limits[slope] = min(lo, intercept), max(hi, intercept)
        if len(limits) < 2:
            return 0.0
        xmin = ymin = float("inf")
        xmax = ymax = -xmin
        slopes = sorted(limits)
        for a, b in zip(slopes, slopes[1:]):
            low_a, high_a = limits[a]
            low_b, high_b = limits[b]
            gap = b - a
            xmin = min(xmin, (low_a - high_b) / gap)
            xmax = max(xmax, (high_a - low_b) / gap)
            ymin = min(ymin, (b * low_a - a * high_b) / gap)
            ymax = max(ymax, (b * high_a - a * low_b) / gap)
        return (xmax - xmin) * (ymax - ymin)
