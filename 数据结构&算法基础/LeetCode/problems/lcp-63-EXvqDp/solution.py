class Solution:
    def ballGame(self, num, plate):
        h, w = len(plate), len(plate[0])
        if min(h, w) < 2:
            return []
        step = w + 2
        line = "#" * step + "".join("#" + row + "#" for row in plate) + "#" * step
        delta = (1, step, -1, -step)
        ans = []

        def shoot(r, c, d):
            p = (r + 1) * step + c + 1
            if line[p] != ".":
                return
            for _ in range(num):
                p += delta[d]
                tile = line[p]
                if tile == ".":
                    continue
                if tile == "#":
                    return
                if tile == "O":
                    ans.append([r, c])
                    return
                d = (d + (1 if tile == "E" else -1)) & 3

        for i in range(1, h - 1):
            shoot(i, 0, 0)
            shoot(i, w - 1, 2)
        for j in range(1, w - 1):
            shoot(0, j, 1)
            shoot(h - 1, j, 3)
        return ans
