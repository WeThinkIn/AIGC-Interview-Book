class Solution:
    def largestDivisibleSubset(self, nums):
        levels = []
        prev = {}
        for x in sorted(nums):
            for depth in range(len(levels) - 1, -1, -1):
                found = None
                for v in levels[depth]:
                    if v * 2 > x:
                        break
                    if x % v == 0:
                        found = v
                        break
                if found is not None:
                    prev[x] = found
                    dest = depth + 1
                    break
            else:
                dest = 0
            if dest == len(levels):
                levels.append([])
            levels[dest].append(x)
        out = []
        v = levels[-1][0]
        while v is not None:
            out.append(v)
            v = prev.get(v)
        return out[::-1]
