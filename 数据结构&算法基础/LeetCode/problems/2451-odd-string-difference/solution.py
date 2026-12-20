class Solution:
    def oddString(self, words):
        def signature(w):
            return tuple(ord(c) - ord(w[0]) for c in w)

        a, b = map(signature, words[:2])
        if a != b:
            return words[1] if signature(words[2]) == a else words[0]
        for i in range(2, len(words)):
            w = words[i]
            if signature(w) != a:
                return w
