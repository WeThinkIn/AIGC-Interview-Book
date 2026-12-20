# 1284. 转化为全零矩阵的最少反转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-flips-to-convert-binary-matrix-to-zero-matrix/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

一次可翻转某格及其上下左右邻居，求把二元矩阵变为全零的最少次数。

## 把整个小矩阵编码为位掩码做广度优先搜索

给每个位置分配一位，预计算每次翻转会影响哪些位。从初始掩码出发，逐层异或每个操作掩码，记录已经访问的状态。

## 为什么成立

异或与翻转规则完全一致。所有操作都只需一步，广度优先搜索第一次遇到全零状态时给出最短操作序列的长度。

## Python 3 实现

```python
class Solution:
    def minFlips(self, mat):
        m, n = len(mat), len(mat[0])
        state = sum(
            x << (i * n + j) for i, row in enumerate(mat) for j, x in enumerate(row)
        )
        masks = []
        for i in range(m):
            for j in range(n):
                masks.append(
                    sum(
                        1 << (a * n + b)
                        for a, b in (
                            (i, j),
                            (i - 1, j),
                            (i + 1, j),
                            (i, j - 1),
                            (i, j + 1),
                        )
                        if 0 <= a < m and 0 <= b < n
                    )
                )
        seen = {state}
        q = [(state, 0)]
        for x, d in q:
            if not x:
                return d
            for v in masks:
                y = x ^ v
                if y not in seen:
                    seen.add(y)
                    q.append((y, d + 1))
        return -1
```

时间为 O(b·2ᵇ)，b=mn，辅助空间为 O(2ᵇ)。

## 边界与验证

最多九个格子，状态总数不超过 512。初态全零时无需操作，遍历完仍找不到零则无解。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 广度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
