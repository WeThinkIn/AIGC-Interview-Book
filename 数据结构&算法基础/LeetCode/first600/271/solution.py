class Codec:
    def encode(self, strs):
        return "".join(str(len(v)) + "#" + v for v in strs)

    def decode(self, s):
        ans = []
        p = 0
        while p < len(s):
            end = s.index("#", p)
            size = int(s[p:end])
            p = end + 1
            ans.append(s[p : p + size])
            p += size
        return ans
