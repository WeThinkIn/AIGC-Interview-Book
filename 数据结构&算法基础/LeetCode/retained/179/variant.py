class Solution:
    def largestNumber(self, nums):
        parts = list(map(str, nums))
        width = 2 * max(map(len, parts))
        parts.sort(
            key=lambda s: (s * ((width + len(s) - 1) // len(s)))[:width], reverse=True
        )
        return "0" if parts[0] == "0" else "".join(parts)
