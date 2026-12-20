# 136. 只出现一次的数字

[中国站原题](https://leetcode.cn/problems/single-number/) · 技巧 · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/single-number/submissions/764031120/)已核对 61/61 个用例。运行时间 1 ms，击败 **67.71%**，内存 20.9 MB，击败 54.56%。 [查看同语言对比](../../官方判题.md)

数组中恰有一个整数出现一次，其余都出现两次，找出这个整数。

## 对所有整数做异或归约

用零作为初值，遍历所有数并把它们逐个异或进同一个变量。

## 为什么成立

异或满足结合律和交换律。相同两个整数异或得到零，任意整数与零异或仍为自身，因此全部成对元素抵消后只剩目标值。

## Python 3

```python
class Solution:
    def singleNumber(self, nums):
        unique = 0
        for x in nums:
            unique ^= x
        return unique
```

时间为 O(n)，辅助空间为 O(1) 个整数。

## 对照实现 · 用内建归约逐项异或

将异或运算作为二元归约传给 reduce，保留一个当前累积值。

异或满足交换律和结合律，一对相同数字异或后为零。最终只留下没有配对的值。

时间为 O(n)，辅助空间为 O(1)。题目保证非空。若程序需要处理空数组，可传入初始值并单独定义空数组语义。

```python
from functools import reduce
from operator import xor


class Solution:
    def singleNumber(self, nums):
        return reduce(xor, nums)
```

## 边界与验证

负数也能参与配对抵消。如果其余数字出现三次，一次异或归约不再成立。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 编辑距离](../0072-edit-distance/README.md) · [下一题 · 多数元素](../0169-majority-element/README.md)
