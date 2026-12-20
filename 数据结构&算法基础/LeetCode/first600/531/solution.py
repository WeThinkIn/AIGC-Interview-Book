class Solution:
    def findLonelyPixel(self, picture):
        cols = [0] * len(picture[0])
        solo = [False] * len(cols)
        for row in picture:
            single = row.count("B") == 1
            for j, c in enumerate(row):
                if c == "B":
                    cols[j] += 1
                    solo[j] = single
        return sum(c == 1 and flag for c, flag in zip(cols, solo))
