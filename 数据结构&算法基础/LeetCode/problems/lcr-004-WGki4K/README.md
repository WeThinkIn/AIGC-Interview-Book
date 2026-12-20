# LCR 004. 只出现一次的数字 II

[力扣中国站原题](https://leetcode.cn/problems/WGki4K/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

除一个数字只出现一次外，其余数字均出现三次，找出例外。

## 两个位掩码并行统计模三余数

ones 和 twos 分别记录某一位出现 1 的次数对三取余为一或二。读到的新位为零就保持状态，为一就让对应状态循环前进。

## 为什么成立

每一位只有 00、01、10 三种有效状态。三次相同的输入对任何状态的净影响都为零，所以最终余数为一的位恰好拼成所求整数。

## Python 3 实现

```python
class Solution:
    def singleNumber(self, nums):
        ones = twos = 0
        for x in nums:
            ones = (ones ^ x) & ~twos
            twos = (twos ^ x) & ~ones
        return ones
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第二个掩码依赖刚更新的第一个掩码。负数的符号位也参与相同循环，无需单独枚举三十二位。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
