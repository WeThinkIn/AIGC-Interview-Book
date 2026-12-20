from collections import Counter


class Solution:
    def balancedString(self, s):
        count = Counter(s)
        goal = len(s) // 4
        if max(count.values()) == goal:
            return 0
        left = 0
        best = len(s)
        for right, c in enumerate(s):
            count[c] -= 1
            while max(count.values()) <= goal:
                best = min(best, right - left + 1)
                count[s[left]] += 1
                left += 1
        return best
