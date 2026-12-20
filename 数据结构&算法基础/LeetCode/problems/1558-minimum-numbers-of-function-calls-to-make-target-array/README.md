# 1558. 得到目标数组的最少函数调用次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-numbers-of-function-calls-to-make-target-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

从全零数组出发，允许对一个数加一或把全部数乘二，求得到目标数组的最少操作次数。

## 按二进制位统计单点加一与全局倍增

倒推时先把所有奇数减一，再统一右移。每个一位贡献一次单点操作，右移轮数由最大值位长决定。

## 为什么成立

若做 D 次全局倍增，每次单点操作对最终值贡献不超过 2ᴰ 的二次幂。每个数至少需要与置位数相同的单点操作。若 D 少于最高位下标，最大值的高位需拆成更多次单点操作，每省一次倍增至少多做一次加一。逐位构造达到给出的总数。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums):
        return sum(x.bit_count() for x in nums) + max(0, max(nums).bit_length() - 1)
```

时间为 O(n)，固定字长，辅助空间为 O(1)。

## 边界与验证

全部为零时不需要任何倍增。不同位置的同一轮右移只计一次。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
