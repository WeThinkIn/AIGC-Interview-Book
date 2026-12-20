# 493. 翻转对

[力扣中国站原题](https://leetcode.cn/problems/reverse-pairs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/reverse-pairs/submissions/764052208/)已核对 140/140 个用例。运行时间 448 ms，击败 **99.31%**，内存 29.7 MB，击败 49.83%。 [查看同语言对比](../../官方判题.md)

求所有满足 i<j 且前一数严格大于后一数两倍的下标对数量。

## 用树状数组统计超过两倍阈值的历史值

从左往右遍历，对此前元素按值域排名统计频数。以历史总数减去不大于当前值两倍的数量，得到以本下标结尾的贡献。

## 为什么成立

此前数据正好包含所有符合下标次序的左端点。右侧插入位置覆盖所有小于等于阈值的值，取补集就得到严格大于者。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def reversePairs(self, nums):
        order = sorted(set(nums))
        rank = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)
        ans = 0
        for i, x in enumerate(nums):
            j = bisect_right(order, 2 * x)
            ans += i
            while j:
                ans -= bit[j]
                j -= j & -j
            j = rank[x]
            while j < len(bit):
                bit[j] += 1
                j += j & -j
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

先查询再更新。负数也要按数值次序比较，不能假设当前元素不可能满足自身的两倍比较。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
