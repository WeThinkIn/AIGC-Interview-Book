class Solution:
    def substringXorQueries(self, s, queries):
        keys = {a ^ b for a, b in queries}
        width = max(keys).bit_length()
        found = {}
        p = s.find("0")
        if p >= 0:
            found[0] = [p, p]
        for i, c in enumerate(s):
            if c == "0":
                continue
            x = 0
            for j in range(i, min(i + width, len(s))):
                x = (x << 1) + (s[j] == "1")
                if x in keys and x not in found:
                    found[x] = [i, j]
        return [found.get(a ^ b, [-1, -1]) for a, b in queries]
