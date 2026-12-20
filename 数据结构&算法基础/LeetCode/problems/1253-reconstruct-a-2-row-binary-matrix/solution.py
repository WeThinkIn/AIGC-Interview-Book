class Solution:
    def reconstructMatrix(self, upper, lower, colsum):
        twos = colsum.count(2)
        ones = colsum.count(1)
        if upper < twos or lower < twos or upper + lower != 2 * twos + ones:
            return []
        quota = upper - twos
        a = []
        b = []
        for v in colsum:
            x = int(v == 2 or v == 1 and quota > 0)
            a.append(x)
            b.append(v - x)
            if v == 1 and x:
                quota -= 1
        return [a, b]
