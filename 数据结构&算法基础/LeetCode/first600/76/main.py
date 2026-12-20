from collections import Counter


class Solution:
    def minWindow(self, s: str, t: str) -> str:
        if not t or len(t) > len(s):
            return ""
        need = Counter(t)
        missing, left = len(t), 0
        start, size = 0, len(s) + 1
        for end, char in enumerate(s, 1):
            if char not in need:
                continue
            if need[char] > 0:
                missing -= 1
            need[char] -= 1
            if missing:
                continue
            while s[left] not in need or need[s[left]] < 0:
                if s[left] in need:
                    need[s[left]] += 1
                left += 1
            if end - left < size:
                start, size = left, end - left
            need[s[left]] += 1
            left += 1
            missing += 1
        return s[start : start + size] if size <= len(s) else ""
