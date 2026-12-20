class Solution:
    def minimumBuckets(self, hamsters):
        last = -2
        ans = 0
        for i, c in enumerate(hamsters):
            if c != "H" or last == i - 1:
                continue
            if i + 1 < len(hamsters) and hamsters[i + 1] == ".":
                last = i + 1
            elif i > 0 and hamsters[i - 1] == ".":
                last = i - 1
            else:
                return -1
            ans += 1
        return ans
