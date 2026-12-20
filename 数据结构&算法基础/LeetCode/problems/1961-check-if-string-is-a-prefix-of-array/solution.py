class Solution:
    def isPrefixString(self, s, words):
        i = 0
        for w in words:
            if not s.startswith(w, i):
                return False
            i += len(w)
            if i == len(s):
                return True
        return False
