class Solution:
    def nthUglyNumber(self, n):
        values = [1] * n
        a = b = c = 0
        x, y, z = 2, 3, 5
        for i in range(1, n):
            nxt = x if x < y else y
            if z < nxt:
                nxt = z
            values[i] = nxt
            if x == nxt:
                a += 1
                x = values[a] * 2
            if y == nxt:
                b += 1
                y = values[b] * 3
            if z == nxt:
                c += 1
                z = values[c] * 5
        return values[-1]
