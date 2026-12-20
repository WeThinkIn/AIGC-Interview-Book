# 2235. 两整数相加

[力扣中国站原题](https://leetcode.cn/problems/add-two-integers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

给定两个带符号整数，返回它们的和。

## 直接计算整数和

使用整数加法将两个输入相加并返回结果。

## 为什么成立

整数加法直接给出题目定义的两个操作数之和，输入范围内结果可精确表示。

## Python 3 实现

```python
class Solution:
    def sum(self, num1, num2):
        return num1 + num2
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

允许负数、零以及符号相反且绝对值相等的输入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
