class Solution:
    def getHappyString(self, n, k):
        k -= 1
        if k >= 3 * (1 << (n - 1)):
            return ""
        out = []
        choices = "abc"
        for i in range(n - 1, -1, -1):
            j, k = divmod(k, 1 << i)
            c = choices[j]
            out.append(c)
            choices = "abc".replace(c, "")
        return "".join(out)
