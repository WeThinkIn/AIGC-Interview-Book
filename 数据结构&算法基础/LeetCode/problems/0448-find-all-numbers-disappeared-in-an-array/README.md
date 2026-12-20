# 448. 找到所有数组中消失的数字

[力扣中国站原题](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/submissions/764160399/)已核对 35/35 个用例。运行时间 19 ms，击败 **96.85%**，内存 30.3 MB，击败 76.03%。 [查看同语言对比](../../官方判题.md)

长度为 n 的数组中每个数都在一到 n 内，找出从未出现的数。

## 以负号标记出现过的整数

把值 v 映射到第 v−1 个下标，将那里改为负数。第二次扫描所有仍为正数的位置，输出对应值。

## 为什么成立

位置 i 变为负数当且仅当曾经遇到过值 i+1。重复遇到同一值也不会撤销标记，因此保留正号的位置正好对应缺失值。

## Python 3 实现

```python
class Solution:
    def findDisappearedNumbers(self, nums):
        for x in nums:
            j = abs(x) - 1
            if nums[j] > 0:
                nums[j] = -nums[j]
        return [i + 1 for i, x in enumerate(nums) if x > 0]
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 对照实现 · 字节数组直接标记出现过的正数

开一个按数值寻址的字节数组，读到一个数就将其对应位置标成一，最后收集没有被标记的正下标。

题目规定所有数都在一到 n 之间，每个可能的值有唯一标记。重复写一不改变是否出现的结论。

时间为 O(n)，辅助空间为 O(n)。保留原输入，代价是额外的标记空间。若要满足进阶的原地要求，选用主版。

```python
class Solution:
    def findDisappearedNumbers(self, nums):
        seen = bytearray(len(nums) + 1)
        for x in nums:
            seen[x] = 1
        return [x for x in range(1, len(seen)) if not seen[x]]
```

## 边界与验证

扫描时使用绝对值获取原数字。输入的符号会被改写。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
