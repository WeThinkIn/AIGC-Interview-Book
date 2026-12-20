# 137. 只出现一次的数字 II

[力扣中国站原题](https://leetcode.cn/problems/single-number-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/single-number-ii/submissions/764038021/)已核对 16/16 个用例。运行时间 5 ms，击败 **61.90%**，内存 21.1 MB，击败 12.04%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 二进制计数器到三时同时清空两位

把所有数的同一位分别相加，用两个整数保存每个位的低位与高位。先合并低位进位，再对高低同时为一的位置清零。

每一位只会依次经过零、一、二三个状态。第三个一到来时计数达到三，按掩码清零。重复三次的各位全部抵消，低位掩码最终恰好是单独出现的数。

时间为 O(n)，辅助空间为 O(1)。所有位并行处理，使用固定数量的整数。负数在 Python 的符号扩展下也遵循同样的逐位计数。

```python
class Solution:
    def singleNumber(self, nums):
        low = high = 0
        for x in nums:
            high |= low & x
            low ^= x
            erase = ~(low & high)
            low &= erase
            high &= erase
        return low
```

## 边界与验证

第二个掩码依赖刚更新的第一个掩码。负数的符号位也参与相同循环，无需单独枚举三十二位。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
