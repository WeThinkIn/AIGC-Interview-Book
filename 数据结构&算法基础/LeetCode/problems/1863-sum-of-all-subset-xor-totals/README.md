# 1863. 找出所有子集的异或总和再求和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-all-subset-xor-totals/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将所有子集的异或结果相加，返回总和。

## 按位统计恰有一半子集产生一

先做按位或，得到至少出现过一次的所有二进制位。每个这样的位都会出现在一半子集的异或结果中，整体左移 n−1 位。

## 为什么成立

固定某个出现过的位，任选一个携带该位的元素。对子集切换该元素的选取状态后，这一位必然反转，所有子集两两配对，恰有一半贡献该位。

## Python 3 实现

```python
from functools import reduce
from operator import or_


class Solution:
    def subsetXORSum(self, nums):
        return reduce(or_, nums) << (len(nums) - 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空集的异或值为零。相同数值的不同下标仍然是不同选择。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
