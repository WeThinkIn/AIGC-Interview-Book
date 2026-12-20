class Solution:
    def largestOverlap(self, img1, img2):
        def encode(img):
            return [sum(x << j for j, x in enumerate(row)) for row in img]

        a, b = encode(img1), encode(img2)
        n = len(a)
        best = 0
        for dy in range(1 - n, n):
            pairs = list(zip(a[max(0, dy) :], b[max(0, -dy) :]))
            for dx in range(n):
                best = max(best, sum(((x << dx) & y).bit_count() for x, y in pairs))
                if dx:
                    best = max(best, sum(((x >> dx) & y).bit_count() for x, y in pairs))
        return best
