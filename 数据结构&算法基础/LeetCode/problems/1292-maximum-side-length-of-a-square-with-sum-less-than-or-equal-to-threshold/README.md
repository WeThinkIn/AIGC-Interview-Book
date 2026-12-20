# 1292. 元素和小于等于阈值的正方形的最大边长

[力扣中国站原题](https://leetcode.cn/problems/maximum-side-length-of-a-square-with-sum-less-than-or-equal-to-threshold/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

在非负矩阵中找出元素总和不超过指定阈值的最大正方形边长。

## 构造前缀和时只尝试将最佳边长增加一

按行构建二维前缀和。把当前格作为右下角，只检查边长为目前最优值加一的正方形是否存在且满足阈值。

## 为什么成立

若当前有边长 k 的可行正方形，其去掉最后一行一列的左上方子正方形也可行，且右下角更早被访问。所以扫描到此处时历史最优至少是 k−1，不可能漏掉跨越两级的提升。

## Python 3 实现

```python
class Solution:
    def maxSideLength(self, mat, threshold):
        m, n = len(mat), len(mat[0])
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        best = 0
        for i, row in enumerate(mat, 1):
            total = 0
            for j, x in enumerate(row, 1):
                total += x
                dp[i][j] = dp[i - 1][j] + total
                k = best + 1
                if (
                    i >= k
                    and j >= k
                    and dp[i][j] - dp[i - k][j] - dp[i][j - k] + dp[i - k][j - k]
                    <= threshold
                ):
                    best = k
        return best
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

论证依赖格子非负。没有合法单格时答案保持零。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
