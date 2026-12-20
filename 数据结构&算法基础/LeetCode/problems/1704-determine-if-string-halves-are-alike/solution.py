class Solution:
    def halvesAreAlike(self, s):
        vowels = set("aeiouAEIOU")
        m = len(s) // 2
        return sum((s[i] in vowels) - (s[i + m] in vowels) for i in range(m)) == 0
