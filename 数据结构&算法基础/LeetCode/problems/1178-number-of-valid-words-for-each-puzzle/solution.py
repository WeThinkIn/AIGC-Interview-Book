from collections import Counter


class Solution:
    def findNumOfValidWords(self, words, puzzles):
        def mask(s):
            v = 0
            for c in s:
                v |= 1 << (ord(c) - 97)
            return v

        freq = Counter()
        for w in words:
            v = mask(w)
            if v.bit_count() <= 7:
                freq[v] += 1
        ans = []
        for p in puzzles:
            first = mask(p[0])
            rest = mask(p[1:])
            sub = rest
            total = 0
            while True:
                total += freq.get(first | sub, 0)
                if not sub:
                    break
                sub = (sub - 1) & rest
            ans.append(total)
        return ans
