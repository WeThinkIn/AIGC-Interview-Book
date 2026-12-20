class Solution:
    def brokenCalc(self, startValue, target):
        steps = 0
        while target > startValue:
            if target % 2:
                target += 1
            else:
                target //= 2
            steps += 1
        return steps + startValue - target
