class Solution:
    def findStrobogrammatic(self, n):
        parts = ["0", "1", "8"] if n % 2 else [""]
        for width in range(n % 2 + 2, n + 1, 2):
            pairs = (
                ("11", "69", "88", "96")
                if width == n
                else ("00", "11", "69", "88", "96")
            )
            parts = [p[0] + s + p[1] for s in parts for p in pairs]
        return parts
