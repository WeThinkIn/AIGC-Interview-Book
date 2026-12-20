class Solution:
    def validPalindrome(self, s):
        i, j = 0, len(s) - 1
        while i < j and s[i] == s[j]:
            i += 1
            j -= 1
        if i >= j:
            return True

        def same(lo, hi):
            while lo < hi:
                if s[lo] != s[hi]:
                    return False
                lo += 1
                hi -= 1
            return True

        return same(i + 1, j) or same(i, j - 1)
