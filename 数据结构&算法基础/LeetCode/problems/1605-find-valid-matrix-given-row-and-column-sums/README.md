# 1605. 给定行和列的和求可行矩阵

[力扣中国站原题](https://leetcode.cn/problems/find-valid-matrix-given-row-and-column-sums/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

给出非负整数矩阵的每行总和与每列总和，构造任意一份符合这些和的矩阵。

## 每填一格就结清至少一行或一列

从左上开始，对当前格分配剩余行和与列和中的较小者。扣除它后跳过已经用尽的行或列，其他位置保持零。

## 为什么成立

每次扣除相同的数，剩余行列总量仍然相等且非负。至少一行或一列被结清，任一方向结束时另一方向的剩余总和也必为零。

## Python 3 实现

```python
class Solution:
    def restoreMatrix(self, rowSum, colSum):
        rows = rowSum[:]
        cols = colSum[:]
        m, n = len(rows), len(cols)
        answer = [[0] * n for _ in range(m)]
        i = j = 0
        while i < m and j < n:
            value = min(rows[i], cols[j])
            answer[i][j] = value
            rows[i] -= value
            cols[j] -= value
            if rows[i] == 0:
                i += 1
            if cols[j] == 0:
                j += 1
        return answer
```

时间为 O(mn) 含结果初始化，辅助空间为 O(m+n) 不计结果。

## 边界与验证

某行某列的初始总和可以为零。工作数组复制输入以避免改动调用方数据，非零填充至多进行 m+n−1 次。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵 · 网络流

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
