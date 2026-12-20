class Solution:
    def minimumRecolors(self, blocks, k):
        count = blocks.count("W", 0, k)
        best = count
        for i in range(k, len(blocks)):
            count += (blocks[i] == "W") - (blocks[i - k] == "W")
            if count < best:
                best = count
        return best
