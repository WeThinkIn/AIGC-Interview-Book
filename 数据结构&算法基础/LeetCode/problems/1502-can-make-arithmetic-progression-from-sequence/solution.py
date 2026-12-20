class Solution:
    def canMakeArithmeticProgression(self, arr):
        lo, hi = min(arr), max(arr)
        if lo == hi:
            return True
        step, r = divmod(hi - lo, len(arr) - 1)
        if r:
            return False
        seen = set()
        for x in arr:
            if x in seen or (x - lo) % step:
                return False
            seen.add(x)
        return True
