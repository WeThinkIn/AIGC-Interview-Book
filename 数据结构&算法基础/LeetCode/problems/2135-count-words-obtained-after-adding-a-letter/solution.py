class Solution:
    def wordCount(self, startWords, targetWords):
        def mask(w):
            value = 0
            for ch in w:
                value |= 1 << (ord(ch) - 97)
            return value

        starts = {mask(w) for w in startWords}
        ans = 0
        for w in targetWords:
            value = mask(w)
            bits = value
            while bits:
                bit = bits & -bits
                if value ^ bit in starts:
                    ans += 1
                    break
                bits -= bit
        return ans
