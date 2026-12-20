class Solution:
    def equalSubstring(self, s, t, maxCost):
        left = 0
        for i, x in enumerate(s):
            maxCost -= abs(ord(x) - ord(t[i]))
            if maxCost < 0:
                maxCost += abs(ord(s[left]) - ord(t[left]))
                left += 1
        return len(s) - left
