class Solution:
    def isPalindrome(self, s):
        i, j = 0, len(s) - 1
        while i < j:
            a, b = s[i], s[j]
            if not a.isalnum():
                i += 1
            elif not b.isalnum():
                j -= 1
            elif a.lower() != b.lower():
                return False
            else:
                i += 1
                j -= 1
        return True
