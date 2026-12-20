class Solution:
    def countVowelSubstrings(self, word):
        last = {}
        start = ans = 0
        for i, c in enumerate(word):
            if c not in "aeiou":
                last.clear()
                start = i + 1
            else:
                last[c] = i
                if len(last) == 5:
                    ans += min(last.values()) - start + 1
        return ans
