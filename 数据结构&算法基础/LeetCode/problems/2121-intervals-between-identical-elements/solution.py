class Solution:
    def getDistances(self, arr):
        out = [0] * len(arr)
        for indices in (range(len(arr)), range(len(arr) - 1, -1, -1)):
            seen = {}
            for i in indices:
                value = arr[i]
                count, total = seen.get(value, (0, 0))
                out[i] += abs(i * count - total)
                seen[value] = (count + 1, total + i)
        return out
