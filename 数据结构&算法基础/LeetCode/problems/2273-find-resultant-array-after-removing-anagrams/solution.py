class Solution:
    def removeAnagrams(self, words):
        prev = None
        ans = []
        for w in words:
            key = sorted(w)
            if key != prev:
                ans.append(w)
                prev = key
        return ans
