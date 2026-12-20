class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        stars = wild = 0
        fixed = {}
        bit = 1
        previous = ""
        for ch in p:
            if ch == "*":
                if previous == "*":
                    continue
                stars |= bit
            elif ch == "?":
                wild |= bit
            else:
                fixed[ch] = fixed.get(ch, 0) | bit
            bit <<= 1
            previous = ch
        active = 1 | ((stars & 1) << 1)
        for ch in s:
            active = (active & stars) | ((active & (wild | fixed.get(ch, 0))) << 1)
            if not active:
                return False
            active |= (active & stars) << 1
        return bool(active & bit)
