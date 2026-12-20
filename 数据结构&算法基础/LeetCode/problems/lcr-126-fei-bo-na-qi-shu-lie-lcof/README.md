# LCR 126. 斐波那契数

[力扣中国站原题](https://leetcode.cn/problems/fei-bo-na-qi-shu-lie-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

求斐波那契数列第 n 项对给定模数的余数。

## 滚动保留相邻两项

从第零项和第一项开始，逐步把相邻两项替换成后一项及两项之和。

## 为什么成立

经过 i 次替换后，两个变量恰好保存第 i 项与第 i+1 项。循环 n 次后取第一个值即可。

## Python 3 实现

```python
class Solution:
    def fib(self, n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a % 1000000007
```

时间为 O(n)，辅助空间为 O(1) 题目范围内。

## 边界与验证

n 至多一百，Python 整数可以精确容纳全部中间结果，最后再取模。

本地通过 3 组公开输入和 101 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
