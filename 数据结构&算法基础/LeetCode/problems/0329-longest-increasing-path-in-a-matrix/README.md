# 329. 矩阵中的最长递增路径

[力扣中国站原题](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/submissions/764145949/)已核对 139/139 个用例。运行时间 71 ms，击败 **99.68%**，内存 19.9 MB，击败 99.19%。 [查看同语言对比](../../官方判题.md)

沿上下左右严格递增地移动，求网格中的最长路径长度。

## 从局部最大值开始逐层移除网格中的点

把每个格子指向更大的相邻格子，统计剩余出边数。从所有出度为零的位置开始，每轮移除这一层并更新较小邻居的出度。

## 为什么成立

沿边数值严格上升，所以图没有环。一个位置被移除的轮数恰好比所有更大邻居的最大轮数多一，正是从这里出发的最长路径长度。

## Python 3 实现

```python
class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        degree = [[0] * n for _ in range(m)]
        layer = []

        def near(i, j):
            if i:
                yield i - 1, j
            if i + 1 < m:
                yield i + 1, j
            if j:
                yield i, j - 1
            if j + 1 < n:
                yield i, j + 1

        for i in range(m):
            for j in range(n):
                d = sum(matrix[u][v] > matrix[i][j] for u, v in near(i, j))
                degree[i][j] = d
                if d == 0:
                    layer.append((i, j))
        length = 0
        while layer:
            length += 1
            following = []
            for i, j in layer:
                for u, v in near(i, j):
                    if matrix[u][v] < matrix[i][j]:
                        degree[u][v] -= 1
                        if not degree[u][v]:
                            following.append((u, v))
            layer = following
        return length
```

时间为 O(mn)，辅助空间为 O(mn)。

## 对照实现 · 铺平矩阵后逐层删除局部极大值

在非负矩阵外补一圈负数并按行展开，用一个字节记录每格有几个更大邻居。每一轮同时取出所有计数为零的格子，更新其较小邻居。

局部极大值能形成的最长递增路径长为一。一个位置要等到所有更大的邻居都出队才出队，所在轮次恰等于这些邻居轮次的最大值加一。

时间为 O(mn)，辅助空间为 O(mn)。哨兵计数始终为零，不会入队。增加一圈元素与展平数组可省去边界分支和重复生成邻居的开销。

```python
class Solution:
    def longestIncreasingPath(self, matrix):
        m, n = len(matrix), len(matrix[0])
        w = n + 2
        a = [-1] * w
        for row in matrix:
            a.append(-1)
            a.extend(row)
            a.append(-1)
        a.extend([-1] * w)
        out = bytearray(len(a))
        queue = []
        for base in range(w, (m + 1) * w, w):
            for i in range(base + 1, base + n + 1):
                x = a[i]
                d = (a[i - 1] > x) + (a[i + 1] > x) + (a[i - w] > x) + (a[i + w] > x)
                if d:
                    out[i] = d
                else:
                    queue.append(i)
        answer = 0
        while queue:
            nxt = []
            answer += 1
            for i in queue:
                x = a[i]
                for j in (i - 1, i + 1, i - w, i + w):
                    if a[j] < x and out[j]:
                        out[j] -= 1
                        if out[j] == 0:
                            nxt.append(j)
            queue = nxt
        return answer
```

## 边界与验证

相等的格子不能互相转移。分层处理可避免长路径引发递归深度问题。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
