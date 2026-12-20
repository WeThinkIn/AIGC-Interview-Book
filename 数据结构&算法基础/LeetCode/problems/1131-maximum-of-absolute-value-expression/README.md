# 1131. 绝对值表达式的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-of-absolute-value-expression/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

选取两个下标，最大化两组数组在这两个下标上的绝对差与下标绝对差之和。

## 枚举四种符号组合并求线性表达式极差

把绝对值展开成带正负号的差值。固定下标项为正，枚举两个数值项的四组符号，分别求线性表达式的最大值减最小值。

## 为什么成立

交换两个下标等价于同时翻转所有符号，不会改变极差，所以八种符号只需计算四种。每种组合的两端可以独立选取最大与最小项。

## Python 3 实现

```python
class Solution:
    def maxAbsValExpr(self, arr1, arr2):
        ans = 0
        for p, q in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            lo = hi = p * arr1[0] + q * arr2[0]
            for i, (x, y) in enumerate(zip(arr1, arr2)):
                v = p * x + q * y + i
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            ans = max(ans, hi - lo)
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组元素可以为负，使用第一项初始化极值，不把区间外的零当成候选。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
