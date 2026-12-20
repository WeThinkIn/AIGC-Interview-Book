class Solution:
    def exclusiveTime(self, n, logs):
        times = [0] * n
        stack = []
        cursor = 0
        for line in logs:
            name, op, stamp = line.split(":")
            t = int(stamp)
            if op == "start":
                if stack:
                    times[stack[-1]] += t - cursor
                stack.append(int(name))
                cursor = t
            else:
                times[stack.pop()] += t + 1 - cursor
                cursor = t + 1
        return times
