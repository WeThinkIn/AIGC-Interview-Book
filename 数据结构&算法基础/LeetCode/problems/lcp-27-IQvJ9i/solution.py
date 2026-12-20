class BlackBox:
    def __init__(self, n: int, m: int):
        p = 2 * (m + n)
        corners = {0: -1, m: 1, m + n: -1, 2 * m + n: 1}
        self.positions = [{} for _ in range(p)]
        self.loops = []
        self.active = []
        for start in range(p):
            for slope in (-1, 1):
                if slope in self.positions[start] or corners.get(start, slope) != slope:
                    continue
                line = []
                ident = len(self.loops)
                hole, direction = start, slope
                while direction not in self.positions[hole]:
                    self.positions[hole][direction] = (ident, len(line))
                    line.append(hole)
                    hole = (-hole if direction == 1 else 2 * m - hole) % p
                    if hole not in corners:
                        direction = -direction
                self.loops.append(line)
                self.active.append(0)

    def open(self, index: int, direction: int) -> int:
        positions = self.positions[index]
        for loop, pos in positions.values():
            self.active[loop] |= 1 << pos
        loop, pos = positions[direction]
        hits = self.active[loop]
        after = hits & (-2 << pos)
        chosen = after or hits
        k = (chosen & -chosen).bit_length() - 1
        return self.loops[loop][k]

    def close(self, index: int) -> None:
        for loop, pos in self.positions[index].values():
            self.active[loop] &= ~(1 << pos)
