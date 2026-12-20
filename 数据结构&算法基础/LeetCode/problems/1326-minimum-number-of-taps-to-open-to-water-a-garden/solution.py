class Solution:
    def minTaps(self, n, ranges):
        reach = [0] * (n + 1)
        for i, r in enumerate(ranges):
            l = max(0, i - r)
            reach[l] = max(reach[l], i + r)
        end = far = count = 0
        for i in range(n):
            far = max(far, reach[i])
            if i == end:
                if far <= i:
                    return -1
                count += 1
                end = far
                if end >= n:
                    return count
        return count
