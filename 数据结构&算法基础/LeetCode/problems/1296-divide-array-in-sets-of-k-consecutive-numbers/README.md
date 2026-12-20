# 1296. 划分数组为连续数字的集合

[力扣中国站原题](https://leetcode.cn/problems/divide-array-in-sets-of-k-consecutive-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

判断能否把数组中的所有数字划分成若干个长度为 k 的连续整数序列。

## 最小剩余值必须开启一批连续组

统计每种值的次数，从小到大访问。当前最小值还剩多少份，就从它开始同时开出多少组，把后续 k 个对应位置的计数一并扣去。

## 为什么成立

没有更小的值可用时，当前最小值只能成为所在组的起点。因而这批扣减是每种合法划分都必须做的。每次成功扣减至少消耗一个数，总成功次数不超过 n。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isPossibleDivide(self, nums, k):
        if len(nums) % k:
            return False
        counts = Counter(nums)
        for x in sorted(counts):
            copies = counts[x]
            if copies == 0:
                continue
            for y in range(x, x + k):
                if counts[y] < copies:
                    return False
                counts[y] -= copies
        return True
```

时间为 O(n+u log u)，辅助空间为 O(u)。

## 边界与验证

重复值必须同步成组。若某个后继的份数不足，立即无解。u 是不同数字数。

本地通过 3 组公开输入和 43 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
