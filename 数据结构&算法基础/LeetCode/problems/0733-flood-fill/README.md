# 733. 图像渲染

[力扣中国站原题](https://leetcode.cn/problems/flood-fill/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/flood-fill/submissions/764155758/)已核对 279/279 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 98.75%。 [查看同语言对比](../../官方判题.md)

将与指定像素四向连通且原色相同的区域替换为新颜色。

## 改色同时标记已访问像素

保存原色，把起点先改色再压栈。取出一个像素时只收集仍为原色的有效相邻像素，并立即改色。

## 为什么成立

每个入栈像素都有从起点出发的同色路径。沿任何合法路径，前一个像素出栈时都会发现下一个尚未改色的像素，因此区域被完整覆盖。

## Python 3 实现

```python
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
```

时间为 O(mn)，辅助空间为 O(mn) 最坏。

## 边界与验证

新色与原色相同时立即返回，否则改色无法充当访问标记。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
