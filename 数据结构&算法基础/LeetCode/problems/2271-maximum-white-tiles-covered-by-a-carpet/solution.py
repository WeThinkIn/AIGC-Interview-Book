class Solution:
    def maximumWhiteTiles(self, tiles, carpetLen):
        tiles.sort()
        left = covered = best = 0
        for l, r in tiles:
            if r - l + 1 >= carpetLen:
                return carpetLen
            covered += r - l + 1
            start = r - carpetLen + 1
            while tiles[left][1] < start:
                a, b = tiles[left]
                covered -= b - a + 1
                left += 1
            best = max(best, covered - max(0, start - tiles[left][0]))
        return best
