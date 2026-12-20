class Solution:
    def kMirror(self, k, n):
        def mirror(n):
            x = n
            rev = 0
            while x:
                x, d = divmod(x, k)
                rev = rev * k + d
            return rev == n

        ans = 0
        lo = 1
        while True:
            for odd in (True, False):
                for h in range(lo, lo * 10):
                    s = str(h)
                    x = int(s + (s[:-1] if odd else s)[::-1])
                    if mirror(x):
                        ans += x
                        n -= 1
                        if not n:
                            return ans
            lo *= 10
