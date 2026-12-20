# 744. 寻找比目标字母大的最小字母

[力扣中国站原题](https://leetcode.cn/problems/find-smallest-letter-greater-than-target/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/find-smallest-letter-greater-than-target/submissions/764156268/)已核对 167/167 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.3 MB，击败 85.24%。 [查看同语言对比](../../官方判题.md)

求有序字母表中严格大于目标的最小字母，末尾之后回到首项。

## 找严格右插入点

用二分查找目标的右插入位置，若已经越过数组就取首项。

## 为什么成立

右插入点前面所有字符都不大于目标。非递减次序保证后面第一项恰好是最小的可行字母。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def nextGreatestLetter(self, letters, target):
        i = bisect_right(letters, target)
        return letters[i] if i < len(letters) else letters[0]
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

重复出现的目标字母必须全部跳过。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
