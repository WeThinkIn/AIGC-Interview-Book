class Solution:
    def convert(self, s, numRows):
        if numRows == 1 or numRows >= len(s):
            return s
        gap = 2 * numRows - 2
        out = [s[::gap]]
        for i in range(1, numRows - 1):
            down = s[i::gap]
            up = s[gap - i :: gap]
            row = [""] * (len(down) + len(up))
            row[::2] = down
            row[1::2] = up
            out.append("".join(row))
        out.append(s[numRows - 1 :: gap])
        return "".join(out)
