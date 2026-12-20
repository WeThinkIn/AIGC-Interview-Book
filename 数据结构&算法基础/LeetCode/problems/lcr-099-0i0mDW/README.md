# LCR 099. 最小路径和

[力扣中国站原题](https://leetcode.cn/problems/0i0mDW/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从左上角出发，只能向右或向下，求到达右下角的最小路径和。

## 把到达每个格子的最低代价写回网格

按从上到下、从左到右的顺序更新。内部格把原值加到上方与左方累计代价中的较小者上。首行只能从左来，首列只能从上来。

## 为什么成立

进入任意格子的最后一步必来自上方或左方。两者都在当前格之前计算完成，采用其中较小的最优前缀就能得到当前格的最小总和。

## Python 3 实现

```python
class Solution:
    def minPathSum(self, grid):
        for i, row in enumerate(grid):
            for j in range(len(row)):
                if i and j:
                    row[j] += min(grid[i - 1][j], row[j - 1])
                elif i:
                    row[j] += grid[i - 1][j]
                elif j:
                    row[j] += row[j - 1]
        return grid[-1][-1]
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

起点值只能计入一次。此写法会覆盖网格，若调用方要保留原数据，可用一行滚动数组替代。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
