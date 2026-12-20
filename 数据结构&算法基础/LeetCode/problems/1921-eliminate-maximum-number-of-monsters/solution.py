class Solution:
    def eliminateMaximum(self, dist, speed):
        n = len(dist)
        due = [0] * n
        for d, v in zip(dist, speed):
            latest = (d - 1) // v
            if latest < n:
                due[latest] += 1
        count = 0
        for t, x in enumerate(due):
            count += x
            if count > t + 1:
                return t + 1
        return n
