# 2428. 沙漏的最大总和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-of-an-hourglass/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

在网格中选择沙漏形的七个元素，求它们的最大总和。

## 按中心位置枚举沙漏的七个格子

同步读取三条连续行，依次枚举中间行的每个内部列，将上行三格、中间一格和下行三格相加并更新最大值。

## 为什么成立

沙漏由中心格唯一确定，中心不能在边界。遍历所有允许的行列组合恰好覆盖每个沙漏一次，每个候选只需七项相加。

## Python 3 实现

```python
class Solution:
    def maxSum(self, grid):
        best = 0
        for i in range(1, len(grid) - 1):
            a, b, c = grid[i - 1], grid[i], grid[i + 1]
            for j in range(1, len(b) - 1):
                value = a[j - 1] + a[j] + a[j + 1] + b[j] + c[j - 1] + c[j] + c[j + 1]
                if value > best:
                    best = value
        return best
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

题目保证元素非负，最大值可从零开始。矩阵恰好三行三列时只有一个沙漏。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
