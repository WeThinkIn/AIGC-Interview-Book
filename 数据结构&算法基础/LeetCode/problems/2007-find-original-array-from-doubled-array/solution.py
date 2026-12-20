from collections import Counter


class Solution:
    def findOriginalArray(self, changed):
        if len(changed) % 2:
            return []
        freq = Counter(changed)
        if freq[0] % 2:
            return []
        ans = [0] * (freq[0] // 2)
        for x in sorted(freq):
            if x and freq[x]:
                c = freq[x]
                if freq[2 * x] < c:
                    return []
                freq[2 * x] -= c
                ans.extend([x] * c)
        return ans
