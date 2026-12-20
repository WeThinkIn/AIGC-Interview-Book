# 741. 摘樱桃

[力扣中国站原题](https://leetcode.cn/problems/cherry-pickup/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/cherry-pickup/submissions/764156106/)已核对 60/60 个用例。运行时间 93 ms，击败 **100.00%**，内存 19 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

从左上往返右下，避开障碍并让两程合计取得的樱桃数尽可能多。

## 把往返路径改写成同步前进的两条路径

反转回程得到两个从左上出发的行者。走了 t 步后，行号确定列号，只需保存两人的行号。交换两人并不会改变结果，只维护行号有序的一半状态。

## 为什么成立

任一格只能在固定的步数到达，两条路径访问同一格时必然同时到达。因此只在两人重合时少算一份收益。枚举上一轮的四种方向组合并取最大值即可。

## Python 3 实现

```python
class Solution:
    def cherryPickup(self, grid):
        n = len(grid)
        dp = [[-1] * n for _ in range(n)]
        dp[0][0] = grid[0][0]
        for t in range(1, 2 * n - 1):
            lo = max(0, t - n + 1)
            hi = min(n, t + 1)
            for i in range(hi - 1, lo - 1, -1):
                a = grid[i][t - i]
                for j in range(i, lo - 1, -1):
                    b = grid[j][t - j]
                    if a < 0 or b < 0:
                        dp[i][j] = -1
                        continue
                    best = dp[i][j]
                    if j:
                        best = max(best, dp[i][j - 1], dp[i - 1][j - 1])
                    if i > j:
                        best = max(best, dp[i - 1][j])
                    dp[i][j] = best + a + (b if i != j else 0) if best >= 0 else -1
        return max(0, dp[-1][-1])
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

行号从大到小更新，确保前驱仍是上一轮的值。障碍格和不可达状态写成负一，终点不可达时返回零。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
