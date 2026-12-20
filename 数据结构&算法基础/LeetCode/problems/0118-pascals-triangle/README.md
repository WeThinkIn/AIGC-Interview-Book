# 118. 杨辉三角

[中国站原题](https://leetcode.cn/problems/pascals-triangle/) · 动态规划 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/pascals-triangle/submissions/764030388/)已核对 30/30 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 84.22%。 [查看同语言对比](../../官方判题.md)

返回杨辉三角的前 n 行，首行为单个 1。

## 由上一行相邻两项相加得到下一行

第 i 行需要 i+1 个位置。先将整行初始化为 1，只计算两端之间的格子，每格等于上一行的左上和正上两项之和。

## 为什么成立

边界格只有一种选法。内部组合数满足 C(i,j)=C(i−1,j−1)+C(i−1,j)，用这条关系从上一行可以恢复整行。输出本身就包含 n(n+1)/2 个数。

## Python 3

```python
class Solution:
    def generate(self, numRows):
        rows = []
        for i in range(numRows):
            row = [1] * (i + 1)
            for j in range(1, i):
                row[j] = rows[-1][j - 1] + rows[-1][j]
            rows.append(row)
        return rows
```

时间为 O(n²)，辅助空间为 O(1) 不含输出。

## 边界与验证

每一行需要独立列表。复用同一个可变列表会导致更新当前行时改坏旧结果。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 爬楼梯](../0070-climbing-stairs/README.md) · [下一题 · 打家劫舍](../0198-house-robber/README.md)
