class Solution:
    def floodFill(self, image, sr, sc, color):
        before = image[sr][sc]
        if before == color:
            return image
        image[sr][sc] = color
        stack = [(sr, sc)]
        m, n = len(image), len(image[0])
        while stack:
            i, j = stack.pop()
            for x, y in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and image[x][y] == before:
                    image[x][y] = color
                    stack.append((x, y))
        return image
