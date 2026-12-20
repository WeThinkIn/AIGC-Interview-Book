# 1463. 摘樱桃 II

[力扣中国站原题](https://leetcode.cn/problems/cherry-pickup-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

两个机器人从顶行两端出发向下移动，同一格樱桃只能取一次，求总收获最大值。

## 按行同步两个机器人并合并对称状态

按行记录两个列号对应的最大收益，限制左列不超过右列。当前两列最多有九对前驱，取前驱最大收益再加本行收获。

## 为什么成立

两个机器人每步都下移，同一格重复采集只可能发生在同一行。路径交叉时可以交换两者身份，排序后的相邻行位置仍分别至多变化一列，因此只需保留有序列对。

## Python 3 实现

```python
class Solution:
    def cherryPickup(self, grid):
        n = len(grid[0])
        dp = [[-1] * (n + 2) for _ in range(n + 2)]
        dp[1][n] = grid[0][0] + grid[0][-1]
        for step, row in enumerate(grid[1:], 1):
            new = [[-1] * (n + 2) for _ in range(n + 2)]
            for i in range(1, min(n, step + 1) + 1):
                upper, same, lower = dp[i - 1 : i + 2]
                for j in range(max(i, n - step), n + 1):
                    best = max(
                        upper[j - 1],
                        upper[j],
                        upper[j + 1],
                        same[j - 1],
                        same[j],
                        same[j + 1],
                        lower[j - 1],
                        lower[j],
                        lower[j + 1],
                    )
                    if best >= 0:
                        new[i][j] = best + row[i - 1] + (row[j - 1] if i != j else 0)
            dp = new
        return max(map(max, dp))
```

时间为 O(mn²)，辅助空间为 O(n²)。

## 边界与验证

同列相遇只计一份。无效边界和不可到达状态用负一标记，合法收益均非负。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
