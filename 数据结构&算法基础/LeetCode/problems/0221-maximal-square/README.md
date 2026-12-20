# 221. 最大正方形

[力扣中国站原题](https://leetcode.cn/problems/maximal-square/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/maximal-square/submissions/764042623/)已核对 81/81 个用例。运行时间 48 ms，击败 **99.40%**，内存 32.8 MB，击败 15.74%。 [查看同语言对比](../../官方判题.md)

求只包含字符 1 的最大正方形面积。

## 用三个邻接正方形扩展边长

把每格看作候选正方形的右下角。当前格为 1 时，取上、左、左上三处最大边长的最小值加一。用一行数组和一个临时变量保留所需状态。

## 为什么成立

边长为 k 的全一正方形必然包含三个相应的 k−1 阶子正方形。反过来，它们和当前格正好能覆盖整个正方形，所以上界可以达到。

## Python 3 实现

```python
class Solution:
    def maximalSquare(self, matrix):
        dp = [0] * (len(matrix[0]) + 1)
        best = 0
        for row in matrix:
            diag = 0
            for j, c in enumerate(row, 1):
                above = dp[j]
                if c == "1":
                    dp[j] = min(above, dp[j - 1], diag) + 1
                    if dp[j] > best:
                        best = dp[j]
                else:
                    dp[j] = 0
                diag = above
        return best * best
```

时间为 O(mn)，辅助空间为 O(n)，n 为列数。

## 边界与验证

更新前保存原来的上方值，供下一格充当左上角。矩阵元素是字符，最后还要把边长平方。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
