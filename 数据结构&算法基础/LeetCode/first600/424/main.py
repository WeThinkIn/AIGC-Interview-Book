class Solution:
    def characterReplacement(self, s, k):
        count = {}
        left = largest = 0
        for right, c in enumerate(s):
            count[c] = count.get(c, 0) + 1
            largest = max(largest, count[c])
            if right - left + 1 > largest + k:
                count[s[left]] -= 1
                left += 1
        return len(s) - left
