# 228. 汇总区间

[力扣中国站原题](https://leetcode.cn/problems/summary-ranges/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/summary-ranges/submissions/764042964/)已核对 34/34 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 14.31%。 [查看同语言对比](../../官方判题.md)

将严格递增的整数数组写成最少数量的连续区间。

## 扫描最大连续整数段

以第一个未处理元素开段，连续推进到下一个值不再相邻为止。单值直接输出，其余写成首尾范围。

## 为什么成立

两个不连续的数若放入同一区间，就会包含数组中不存在的数字。每个断点都必须分段，而断点之间只用一段即可覆盖。

## Python 3 实现

```python
class Solution:
    def summaryRanges(self, nums):
        out = []
        i = 0
        while i < len(nums):
            start = nums[i]
            while i + 1 < len(nums) and nums[i + 1] == nums[i] + 1:
                i += 1
            end = nums[i]
            out.append(str(start) if start == end else f"{start}->{end}")
            i += 1
        return out
```

时间为 O(n)，按定宽整数计，辅助空间为 O(1)，不计输出。

## 边界与验证

空数组返回空列表。检查下一项之前先确认它确实存在。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
