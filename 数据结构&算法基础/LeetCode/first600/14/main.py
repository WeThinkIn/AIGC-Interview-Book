class Solution:
    def longestCommonPrefix(self, strs: list[str]) -> str:
        lo, hi = min(strs), max(strs)
        for i, (a, b) in enumerate(zip(lo, hi)):
            if a != b:
                return lo[:i]
        return lo[: min(len(lo), len(hi))]
