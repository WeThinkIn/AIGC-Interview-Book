from collections import Counter


class Solution:
    def findBlackPixel(self, picture, target):
        freq = Counter()
        cols = [0] * len(picture[0])
        for row in picture:
            if row.count("B") == target:
                freq["".join(row)] += 1
            for j, c in enumerate(row):
                if c == "B":
                    cols[j] += 1
        return target * sum(
            count == target and c == "B" and cols[j] == target
            for row, count in freq.items()
            for j, c in enumerate(row)
        )
