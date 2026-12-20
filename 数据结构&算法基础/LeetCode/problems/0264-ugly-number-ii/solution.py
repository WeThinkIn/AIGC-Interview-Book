class Solution:
    def nthUglyNumber(self, n):
        values = [1]
        a = b = c = 0
        for _ in range(1, n):
            x = min(values[a] * 2, values[b] * 3, values[c] * 5)
            values.append(x)
            if values[a] * 2 == x:
                a += 1
            if values[b] * 3 == x:
                b += 1
            if values[c] * 5 == x:
                c += 1
        return values[-1]
