class Solution:
    def minArea(self, image, x, y):
        m, n = len(image), len(image[0])

        def boundary(lo, hi, test):
            while lo < hi:
                mid = (lo + hi) // 2
                if test(mid):
                    hi = mid
                else:
                    lo = mid + 1
            return lo

        top = boundary(0, x, lambda i: "1" in image[i])
        down = boundary(x + 1, m, lambda i: "1" not in image[i])

        def black(j):
            return any(image[i][j] == "1" for i in range(top, down))

        left = boundary(0, y, black)
        right = boundary(y + 1, n, lambda j: not black(j))
        return (down - top) * (right - left)
