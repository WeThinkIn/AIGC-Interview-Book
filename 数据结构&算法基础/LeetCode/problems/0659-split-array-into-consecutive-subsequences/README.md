# 659. 分割数组为连续子序列

[力扣中国站原题](https://leetcode.cn/problems/split-array-into-consecutive-subsequences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/split-array-into-consecutive-subsequences/submissions/764151632/)已核对 187/187 个用例。运行时间 4 ms，击败 **97.37%**，内存 20.4 MB，击败 18.42%。 [查看同语言对比](../../官方判题.md)

把非递减数组划分为若干连续整数子序列，每条至少三项。

## 按值分组，优先延长不足三项的序列

按数值分组，记录以上一个值结尾、长度为一、二和至少三的序列条数。优先续上所有短链，再续长链，剩下的才开新链。

## 为什么成立

短链无法就此结束，必须被延长。长链可以结束，但把本来用于开新链的值接到长链上只会减少后面必须补齐的项数，绝不会更差。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def isPossible(self, nums):
        one = two = long = 0
        prev = None
        for x, run in groupby(nums):
            count = sum(1 for _ in run)
            if prev is None or x != prev + 1:
                if one or two:
                    return False
                long = 0
            if count < one + two:
                return False
            extend = min(long, count - one - two)
            one, two, long = count - one - two - extend, one, two + extend
            prev = x
        return not one and not two
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

出现断档时前一组的短链必须全部结束检查。最后仍有长度一或二的序列就无解。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
