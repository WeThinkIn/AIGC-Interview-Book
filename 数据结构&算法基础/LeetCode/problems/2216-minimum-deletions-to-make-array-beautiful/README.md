# 2216. 美化数组的最少删除数

[力扣中国站原题](https://leetcode.cn/problems/minimum-deletions-to-make-array-beautiful/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

删除尽量少的元素，使剩余长度为偶数，且从零开始的每对相邻元素都不相同。

## 让每对不同的数字尽早配成

记住尚未配对的第一个数，跳过与它相同的后续元素，直到遇到不同的数就保留一对，然后从下一位置开始。

## 为什么成立

从当前起点到首次遇到不同值之前，所有数相同，任何合法首对的末端都不可能更早。尽早结束这一对给后续留下最长后缀，逐对贪心能保留最多元素。

## Python 3 实现

```python
class Solution:
    def minDeletion(self, nums):
        first = None
        kept = 0
        for x in nums:
            if first is None:
                first = x
            elif first != x:
                kept += 2
                first = None
        return len(nums) - kept
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最后若剩一个未配对元素就删除。所有元素都相同时可以全部删空。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
