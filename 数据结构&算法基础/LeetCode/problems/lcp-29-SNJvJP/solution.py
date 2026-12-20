class Solution:
    def orchestraLayout(self, num, xPos, yPos):
        r, c = xPos, yPos
        a = min(r, c, num - 1 - r, num - 1 - c)
        b = num - 1 - a
        w = b - a
        before = num * num - (w + 1) ** 2
        if r == a:
            offset = c - a
        elif c == b:
            offset = w + r - a
        elif r == b:
            offset = 2 * w + b - c
        else:
            offset = 3 * w + b - r
        return (before + offset) % 9 + 1
