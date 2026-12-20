# 454. 四数相加 II

[力扣中国站原题](https://leetcode.cn/problems/4sum-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/4sum-ii/submissions/764050286/)已核对 133/133 个用例。运行时间 319 ms，击败 **97.64%**，内存 19.1 MB，击败 90.05%。 [查看同语言对比](../../官方判题.md)

四个数组各选一个下标，统计元素总和为零的下标四元组数。

## 按两两之和拆分四元组

先统计前两个数组每个和的出现次数，再枚举后两个数组的和，累加对应相反数的出现次数。

## 为什么成立

固定后两个下标，能补成零的前两个下标对必须给出唯一的目标和。频数表准确保留了所有下标选择的重数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def fourSumCount(self, nums1, nums2, nums3, nums4):
        pairs = Counter(a + b for a in nums1 for b in nums2)
        return sum(pairs[-c - d] for c in nums3 for d in nums4)
```

时间为 期望 O(n²)，辅助空间为 O(n²)。

## 边界与验证

相同数值的不同下标要分别计数，因此不能只判断某个和是否存在。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
