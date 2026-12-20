# 1277. 统计全为 1 的正方形子矩阵

[力扣中国站原题](https://leetcode.cn/problems/count-square-submatrices-with-all-ones/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

统计二元矩阵中所有元素均为一的正方形子矩阵个数。

## 累计每个右下角能形成的正方形数量

滚动保存每格作为右下角时能形成的最大正方形边长。当前为一时，取上方、左方、左上方三个状态的最小值再加一。

## 为什么成立

边长至少为 k 要求三个相邻位置都能形成边长至少 k−1 的全一正方形，反过来它们加上当前格也恰好覆盖目标正方形。若最大边长为 L，则一到 L 的每个边长都贡献一项。

## Python 3 实现

```python
class Solution:
    def countSquares(self, matrix):
        n = len(matrix[0])
        dp = [0] * (n + 1)
        total = 0
        for row in matrix:
            diag = 0
            for j, v in enumerate(row, 1):
                prev = dp[j]
                dp[j] = 1 + min(dp[j - 1], dp[j], diag) if v else 0
                total += dp[j]
                diag = prev
        return total
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

零格必须把原有状态清零。更新前先保存正上方旧值，供下一列使用。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
