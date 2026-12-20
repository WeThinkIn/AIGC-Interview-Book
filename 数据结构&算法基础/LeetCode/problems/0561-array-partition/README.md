# 561. 数组拆分

[力扣中国站原题](https://leetcode.cn/problems/array-partition/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/array-partition/submissions/764147869/)已核对 85/85 个用例。运行时间 25 ms，击败 **76.09%**，内存 21.2 MB，击败 80.16%。 [查看同语言对比](../../官方判题.md)

将偶数个整数两两配对，最大化每对较小值之和。

## 升序排列后相邻配对

排序后将相邻的两个数成对，累加下标为偶数的项。

## 为什么成立

把最大的数和次大的数配成一组总不会变差。若原来它们分别搭配较小的 a、b，调整后贡献为次大值加上 a、b 中较小者，至少等于 a+b。对剩下的数重复即可。

## Python 3 实现

```python
class Solution:
    def arrayPairSum(self, nums):
        return sum(sorted(nums)[::2])
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

结论对负数和重复值也成立。排序副本使原数组保持不变。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
