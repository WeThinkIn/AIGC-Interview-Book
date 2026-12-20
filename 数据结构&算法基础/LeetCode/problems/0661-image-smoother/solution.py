class Solution:
    def imageSmoother(self, img):
        m, n = len(img), len(img[0])
        columns = [0] * n
        ans = []
        for i in range(m):
            if i == 0:
                columns = img[0].copy()
            if i + 1 < m:
                columns = [x + y for x, y in zip(columns, img[i + 1])]
            if i >= 2:
                columns = [x - y for x, y in zip(columns, img[i - 2])]
            height = 1 + (i > 0) + (i + 1 < m)
            line = []
            total = columns[0]
            for j in range(n):
                if j + 1 < n:
                    total += columns[j + 1]
                if j >= 2:
                    total -= columns[j - 2]
                width = 1 + (j > 0) + (j + 1 < n)
                line.append(total // (height * width))
            ans.append(line)
        return ans
