class Solution:
    def cycleLengthQueries(self, n, queries):
        out = []
        for x, y in queries:
            if x < y:
                x, y = y, x
            delta = x.bit_length() - y.bit_length()
            x >>= delta
            out.append(delta + 2 * (x ^ y).bit_length() + 1)
        return out
