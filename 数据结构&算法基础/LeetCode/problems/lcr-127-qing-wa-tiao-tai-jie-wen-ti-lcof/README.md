# LCR 127. 跳跃训练

[力扣中国站原题](https://leetcode.cn/problems/qing-wa-tiao-tai-jie-wen-ti-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

每次可以跳一格或两格，统计刚好走完指定格数的方案数并取模。

## 按最后一次跳跃的跨度拆分计数

最后一步为一格的方案来自前一格，最后一步为两格的方案来自前两格。维护相邻两个方案数，向前滚动到目标。

## 为什么成立

两类最后一步互斥且覆盖所有非空走法，所以当前项就是前两项之和。模运算与加法相容，每一步都可以取模。

## Python 3 实现

```python
class Solution:
    def trainWays(self, num):
        a, b = 1, 1
        for _ in range(num):
            a, b = b, (a + b) % 1000000007
        return a
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

目标为零也有一种方案，即保持不动。每步相加后取题目要求的模数。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
