# 1301. 最大得分的路径数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-paths-with-max-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

从右下角走到左上角，每步向上、向左或向左上，求绕开障碍的最大得分及最优路径数量。

## 滚动维护最大得分和取得该分数的路径数

按从下到上、从右到左的顺序更新。一个格子有三个来源，取其中可达的最大分数，累加所有同分来源的方案数，再加当前格分值。

## 为什么成立

每条路径的最后一步唯一确定它的来源。较小前缀分数不可能靠同一个格子的得分追上最优值，不同最优来源的路径互不重复。

## Python 3 实现

```python
class Solution:
    def pathsWithMaxScore(self, board):
        n = len(board)
        dp = [(-1, 0)] * (n + 1)
        mod = 1_000_000_007
        for i in range(n - 1, -1, -1):
            diag = (-1, 0)
            for j in range(n - 1, -1, -1):
                down = dp[j]
                c = board[i][j]
                if c == "X":
                    dp[j] = (-1, 0)
                elif c == "S":
                    dp[j] = (0, 1)
                else:
                    prev = (down, dp[j + 1], diag)
                    best = max(x[0] for x in prev)
                    if best == -1:
                        dp[j] = (-1, 0)
                    else:
                        count = sum(v for k, v in prev if k == best)
                        dp[j] = best + (0 if c == "E" else int(c)), count % mod
                diag = down
        return [max(0, dp[0][0]), dp[0][1]]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

用负一表示不可达，不能用取模后的方案数判断可达性。覆盖当前位置之前保存上一行的旧值，供下一格作为对角来源。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
