class Solution:
    def flipAndInvertImage(self, image):
        return [[1 - x for x in reversed(row)] for row in image]
