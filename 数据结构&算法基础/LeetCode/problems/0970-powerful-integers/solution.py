class Solution:
    def powerfulIntegers(self, x, y, bound):
        def powers(a):
            v = 1
            while v < bound:
                yield v
                if a == 1:
                    break
                v *= a

        ans = set()
        for a in powers(x):
            for b in powers(y):
                if a + b > bound:
                    break
                ans.add(a + b)
        return list(ans)
