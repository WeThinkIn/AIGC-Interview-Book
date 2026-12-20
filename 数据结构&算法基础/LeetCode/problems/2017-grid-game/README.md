# 2017. 网格游戏

[力扣中国站原题](https://leetcode.cn/problems/grid-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

两个机器人依次在两行网格中向右或向下走，先手清空经过的格子并希望后手得分尽可能低，求最优结果。

## 枚举先手下移列，比较两段剩余分数

先手在某列从上行转到下行。维护该列右边的上行总分和左边的下行总分，两者较大值是后手的最佳收益，枚举所有列取最小值。

## 为什么成立

先手走后只有右上段和左下段可能有分。后手不能向上返回，至多取得其中一段，但选择最右或最左下移一定能完整拿到相应段。

## Python 3 实现

```python
class Solution:
    def gridGame(self, grid):
        top = sum(grid[0])
        bottom = 0
        ans = top
        for x, y in zip(*grid):
            top -= x
            ans = min(ans, max(top, bottom))
            bottom += y
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

下移列的两格都被先手清空，因此先扣本列上格，计算答案后再加入本列下格。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
