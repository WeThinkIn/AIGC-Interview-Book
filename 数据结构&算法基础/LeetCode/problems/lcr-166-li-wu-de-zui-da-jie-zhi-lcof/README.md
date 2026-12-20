# LCR 166. 珠宝的最高价值

[力扣中国站原题](https://leetcode.cn/problems/li-wu-de-zui-da-jie-zhi-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从左上角开始，每次只能向右或向下移动，求到右下角时能获得的最大珠宝总价值。

## 按行滚动维护到每列的最大价值

用一行数组保存各列的最佳价值。从左到右更新时，同列旧值来自上方，左边新值来自左侧，取两者较大值后加上本格价值。

## 为什么成立

任何到达本格的路径都只能通过上方或左侧。将较优前缀和当前固定价值组合，就包含了到达本格的最优路径。

## Python 3 实现

```python
class Solution:
    def jewelleryValue(self, frame):
        dp = [0] * (len(frame[0]) + 1)
        for row in frame:
            for j, value in enumerate(row, 1):
                dp[j] = max(dp[j - 1], dp[j]) + value
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

格子价值非负，首行与首列可以用零初始化。若允许负数，需要把非法方向初始化为负无穷。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
