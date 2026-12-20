class Solution:
    def ambiguousCoordinates(self, s):
        def forms(t):
            if len(t) == 1 or t[0] != "0":
                yield t
            if t[-1] != "0":
                for i in range(1, len(t)):
                    yield t[:i] + "." + t[i:]
                    if t[0] == "0":
                        break

        s = s[1:-1]
        ans = []
        for k in range(1, len(s)):
            left = list(forms(s[:k]))
            right = list(forms(s[k:]))
            ans.extend(f"({x}, {y})" for x in left for y in right)
        return ans
