# 421. 数组中两个数的最大异或值

[力扣中国站原题](https://leetcode.cn/problems/maximum-xor-of-two-numbers-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/maximum-xor-of-two-numbers-in-an-array/submissions/764048836/)已核对 46/46 个用例。运行时间 1084 ms，击败 **85.38%**，内存 66.8 MB，击败 54.97%。 [查看同语言对比](../../官方判题.md)

求数组中两数按位异或能得到的最大值。

## 逐位试探异或结果的最高可行前缀

从最高位往低位扩展答案前缀，每次先尝试在最低端补一。收集当前长度的全部数字前缀，查找是否存在一对异或等于候选。

## 为什么成立

给定 x 和候选 t，另一个前缀必须是 x 异或 t。高位为一带来的收益超过之后所有低位的总和，因此只要可行就应当保留。

## Python 3 实现

```python
class Solution:
    def findMaximumXOR(self, nums):
        bound = max(nums)
        answer = 0
        for shift in range(bound.bit_length() - 1, -1, -1):
            candidate = (answer << 1) | 1
            prefixes = {x >> shift for x in nums}
            answer = (
                candidate
                if any((x ^ candidate) in prefixes for x in prefixes)
                else candidate - 1
            )
        return answer
```

时间为 期望 O(nB)，辅助空间为 O(n)。

## 边界与验证

B 为最大数字占用的二进制位数。所有数为零时无需进入循环。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 字典树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
