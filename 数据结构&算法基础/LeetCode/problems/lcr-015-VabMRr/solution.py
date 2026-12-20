class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        k = len(p)
        if len(s) < k:
            return []
        want = [0] * 26
        window = [0] * 26
        for ch in p:
            want[ord(ch) - 97] += 1
        result = []
        for i, ch in enumerate(s):
            window[ord(ch) - 97] += 1
            if i >= k:
                window[ord(s[i - k]) - 97] -= 1
            if window == want:
                result.append(i - k + 1)
        return result
