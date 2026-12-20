# 88. 合并两个有序数组

[力扣中国站原题](https://leetcode.cn/problems/merge-sorted-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/merge-sorted-array/submissions/764035842/)已核对 63/63 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 97.11%。 [查看同语言对比](../../官方判题.md)

将两个有序数组原地合并到第一个数组中，它的末尾已经预留足够位置。

## 从预留空间的末尾开始合并

两个游标分别从两段有效元素的末尾开始，每次把较大的值写进当前最右侧空位。第二段用尽即可结束。

## 为什么成立

写入位置为 i+j+1。当第二段还有元素时，该下标严格大于第一段待处理末尾 i，所以不会覆盖未读数据。每次写入的是剩余元素中的最大值。

## Python 3 实现

```python
class Solution:
    def merge(self, nums1: list[int], m: int, nums2: list[int], n: int) -> None:
        i, j = m - 1, n - 1
        for write in range(m + n - 1, -1, -1):
            if j < 0:
                break
            if i >= 0 and nums1[i] > nums2[j]:
                nums1[write] = nums1[i]
                i -= 1
            else:
                nums1[write] = nums2[j]
                j -= 1
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

第一个数组中的有效零与预留零只能通过 m 区分。m 为 0 时要把第二段全部写入。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
