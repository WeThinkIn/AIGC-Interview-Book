class Solution:
    def largestMultipleOfThree(self, digits):
        cnt = [0] * 10
        for v in digits:
            cnt[v] += 1
        r = sum(digits) % 3

        def discard(mod):
            for x in range(mod, 10, 3):
                if cnt[x]:
                    cnt[x] -= 1
                    return True
            return False

        if r and not discard(r):
            if not discard(3 - r) or not discard(3 - r):
                return ""
        s = "".join(str(i) * cnt[i] for i in range(9, -1, -1))
        return "0" if s.startswith("0") else s
