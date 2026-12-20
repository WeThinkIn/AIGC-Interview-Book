# 1137. 第 N 个泰波那契数

[力扣中国站原题](https://leetcode.cn/problems/n-th-tribonacci-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

按前三项之和的递推定义，计算第 n 个泰波那契数。

## 用三个变量滚动保存相邻项

三个变量依次表示当前项与后两项，按原值同时更新，连续前进 n 次。

## 为什么成立

初始状态对应第零、一、二项。若当前三项正确，新的第三项等于这三项之和，前两项则顺次前移，递推保持成立。

## Python 3 实现

```python
class Solution:
    def tribonacci(self, n):
        a, b, c = 0, 1, 1
        for _ in range(n):
            a, b, c = b, c, a + b + c
        return a
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

n 为零时不进入循环，直接返回零。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
