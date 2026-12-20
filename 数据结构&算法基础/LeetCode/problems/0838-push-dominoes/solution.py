class Solution:
    def pushDominoes(self, dominoes):
        out = list(dominoes)
        last = -1
        direction = "L"
        for i, c in enumerate(dominoes + "R"):
            if c == ".":
                continue
            if c == direction:
                for j in range(last + 1, i):
                    out[j] = c
            elif direction == "R":
                a, b = last + 1, i - 1
                while a < b:
                    out[a], out[b] = "R", "L"
                    a += 1
                    b -= 1
            direction, last = c, i
        return "".join(out)
