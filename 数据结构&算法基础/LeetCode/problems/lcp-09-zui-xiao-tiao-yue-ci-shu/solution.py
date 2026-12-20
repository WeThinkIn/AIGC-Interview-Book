class Solution:
    def minJump(self, jump):
        n = len(jump)
        seen = bytearray(n)
        seen[0] = 1
        frontier = [0]
        left = 1
        press = 0
        while frontier:
            press += 1
            nxt = []
            for x in frontier:
                y = x + jump[x]
                if y >= n:
                    return press
                if not seen[y]:
                    seen[y] = 1
                    nxt.append(y)
                if x >= left:
                    for y in range(left, x):
                        if not seen[y]:
                            seen[y] = 1
                            nxt.append(y)
                    left = x + 1
            frontier = nxt
