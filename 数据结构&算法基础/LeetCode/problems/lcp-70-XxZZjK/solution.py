class Solution:
    def sandyLandManagement(self, size):
        starts = [[1, 1]]
        for i in range(size, 1, -1):
            kind = (size - i) % 4
            if kind == 0:
                starts.extend([i, j] for j in range(1, 2 * i, 2))
            elif kind == 1:
                starts.append([i, 2])
            elif kind == 2:
                starts.extend([i, j] for j in range(3, 2 * i, 2))
            else:
                starts.append([i, 1])
        return starts
