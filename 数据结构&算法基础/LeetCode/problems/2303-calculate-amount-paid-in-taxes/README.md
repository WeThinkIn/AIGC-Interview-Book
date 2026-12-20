# 2303. 计算应缴税款总额

[力扣中国站原题](https://leetcode.cn/problems/calculate-amount-paid-in-taxes/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

给定递增的税档上限及对应税率，计算一笔收入的累进税额。

## 分段计算每档应税收入

用上一档上限作为当前档起点，收入和当前档上限的较小值作为终点。按差额乘税率累加，达到收入就停止，最后统一除以一百。

## 为什么成立

各档计税区间首尾衔接且不重叠。收入覆盖的每一部分都只按所在区间的税率计算，整体求和就是应缴税额。

## Python 3 实现

```python
class Solution:
    def calculateTax(self, brackets, income):
        tax = last = 0
        for high, rate in brackets:
            tax += (min(income, high) - last) * rate
            if high >= income:
                break
            last = high
        return tax / 100
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

收入为零时第一档贡献也为零。恰好落在分界点时不会额外进入更高税率档。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
