# 442. 数组中重复的数据

[力扣中国站原题](https://leetcode.cn/problems/find-all-duplicates-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/find-all-duplicates-in-an-array/submissions/764049607/)已核对 29/29 个用例。运行时间 32 ms，击败 **72.73%**，内存 29.6 MB，击败 18.60%。 [查看同语言对比](../../官方判题.md)

数组长度为 n，每个值介于一到 n 且最多出现两次，找出全部重复值。

## 用对应槽位的正负标记已见值

将数值 v 对应到下标 v−1。首次出现时把该位置变为负数，再遇到负标记就输出 v。

## 为什么成立

不同值有不同标记位置，改变正负不会损坏原数值的绝对值。题设至多出现两次，所以一个重复值只会在第二次出现时入选。

## Python 3 实现

```python
class Solution:
    def findDuplicates(self, nums):
        out = []
        for v in nums:
            j = abs(v) - 1
            if nums[j] < 0:
                out.append(j + 1)
            else:
                nums[j] = -nums[j]
        return out
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

当前读到的元素可能已经被标记，先取绝对值。该实现会改写输入数组的符号。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
