class Solution:
    def getCollisionTimes(self, cars):
        out = [-1.0] * len(cars)
        stack = []
        for i in range(len(cars) - 1, -1, -1):
            x, v = cars[i]
            gap = rate = 0
            while stack:
                y, w, a, b = stack[-1]
                if v > w and (not b or (y - x) * b <= a * (v - w)):
                    gap, rate = y - x, v - w
                    out[i] = gap / rate
                    break
                stack.pop()
            stack.append((x, v, gap, rate))
        return out
