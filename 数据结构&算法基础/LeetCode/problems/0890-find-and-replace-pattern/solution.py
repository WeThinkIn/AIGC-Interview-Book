class Solution:
    def findAndReplacePattern(self, words, pattern):
        def matches(w):
            return len(set(w)) == distinct == len(set(zip(w, pattern)))

        distinct = len(set(pattern))
        return [w for w in words if matches(w)]
