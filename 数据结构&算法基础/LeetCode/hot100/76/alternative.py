class Solution:
    def minWindow(self, s, t):
        if len(s) < len(t) or not t:
            return ""
        need = [0] * 128
        for c in t:
            need[ord(c)] += 1
        left = best = 0
        minimum = len(s) + 1
        missing = len(t)
        for end, c in enumerate(s, 1):
            i = ord(c)
            if need[i] > 0:
                missing -= 1
            need[i] -= 1
            if missing:
                continue
            j = ord(s[left])
            while need[j] < 0:
                need[j] += 1
                left += 1
                j = ord(s[left])
            if end - left < minimum:
                best, minimum = left, end - left
                if minimum == len(t):
                    break
            need[j] += 1
            left += 1
            missing = 1
        return "" if minimum > len(s) else s[best : best + minimum]
