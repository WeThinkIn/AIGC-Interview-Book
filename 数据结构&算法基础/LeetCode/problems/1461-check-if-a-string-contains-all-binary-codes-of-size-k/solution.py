class Solution:
    def hasAllCodes(self, s, k):
        need = 1 << k
        if len(s) - k + 1 < need:
            return False
        mask = need - 1
        seen = bytearray(need)
        value = 0
        for i, c in enumerate(s):
            value = ((value << 1) & mask) | (c == "1")
            if i >= k - 1 and not seen[value]:
                seen[value] = 1
                need -= 1
                if not need:
                    return True
        return False
