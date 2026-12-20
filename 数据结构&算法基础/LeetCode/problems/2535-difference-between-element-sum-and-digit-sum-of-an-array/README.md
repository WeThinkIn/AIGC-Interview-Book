# 2535. 数组元素和与数字和的绝对差

[力扣中国站原题](https://leetcode.cn/problems/difference-between-element-sum-and-digit-sum-of-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

求数组元素之和与这些元素各位数字之和的绝对差。

## 逐次剥掉个位，累积九倍商

将一个数写成十倍的商加个位。减去个位并把商留给下一轮，当前一轮的差恰好是九倍的商。

## 为什么成立

按位展开后所有个位贡献都抵消，剩余的九倍商均非负。逐项累加就是所求绝对差。

## Python 3 实现

```python
class Solution:
    def differenceOfSum(self, nums):
        total = 0
        for x in nums:
            while x >= 10:
                x //= 10
                total += 9 * x
        return total
```

时间为 O(D)，D 为所有数字的总位数，辅助空间为 O(1)。

## 边界与验证

一位数本身等于其数位和，直接跳过。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
