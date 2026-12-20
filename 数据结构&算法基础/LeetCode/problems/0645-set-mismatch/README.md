# 645. 错误的集合

[力扣中国站原题](https://leetcode.cn/problems/set-mismatch/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/set-mismatch/submissions/764150796/)已核对 49/49 个用例。运行时间 6 ms，击败 **90.62%**，内存 20.9 MB，击败 12.89%。 [查看同语言对比](../../官方判题.md)

找出一到 n 中被重复写入的数和被它替换掉的数。

## 去重总和同时定位重复值与缺失值

分别求原数组总和、去重后的总和与一到 n 的理论总和，并取两次差值。

## 为什么成立

去重后的集合正好比完整集合少了缺失值，比原数组少了重复值的一次出现。这两个等式唯一决定答案。

## Python 3 实现

```python
class Solution:
    def findErrorNums(self, nums):
        n = len(nums)
        unique = sum(set(nums))
        return [sum(nums) - unique, n * (n + 1) // 2 - unique]
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

题目保证只有一个数重复两次和一个数缺失。返回时重复数排在前面。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
