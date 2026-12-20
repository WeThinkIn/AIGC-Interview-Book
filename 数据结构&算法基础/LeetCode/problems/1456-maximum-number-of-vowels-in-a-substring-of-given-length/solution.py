class Solution:
    def maxVowels(self, s, k):
        vowels = set("aeiou")
        curr = sum(s[i] in vowels for i in range(k))
        best = curr
        for i in range(k, len(s)):
            curr += (s[i] in vowels) - (s[i - k] in vowels)
            if curr > best:
                best = curr
                if best == k:
                    return best
        return best
