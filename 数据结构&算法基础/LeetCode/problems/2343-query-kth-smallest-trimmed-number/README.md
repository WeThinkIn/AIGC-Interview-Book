# 2343. 裁剪数字后查询第 K 小的数字

[力扣中国站原题](https://leetcode.cn/problems/query-kth-smallest-trimmed-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

对多组查询，按每个数字末尾指定长度的数位排序，返回第 k 小数字在原数组中的下标。

## 按裁剪长度离线处理稳定基数排序

按裁剪长度给查询分组，下标初始按原序排列。从个位开始，每增加一位就按新出现的最高位稳定分入十个桶，拼回后回答对应长度的所有查询。

## 为什么成立

稳定排序使新最高位相同的数字仍按低位有序。最初的下标顺序会贯穿所有相同数字，因此裁剪后并列时自然优先选择较小原下标。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def smallestTrimmedNumbers(self, nums, queries):
        ask = defaultdict(list)
        for i, (k, w) in enumerate(queries):
            ask[w].append((i, k - 1))
        ans = [0] * len(queries)
        order = list(range(len(nums)))
        for w in range(1, max(ask) + 1):
            buckets = [[] for _ in range(10)]
            for j in order:
                buckets[ord(nums[j][-w]) - 48].append(j)
            order = [j for bucket in buckets for j in bucket]
            for i, k in ask.get(w, ()):
                ans[i] = order[k]
        return ans
```

时间为 O(nL + q)，L 为最大裁剪长度，辅助空间为 O(n + q)。

## 边界与验证

等长后缀带有前导零也可直接按数位比较。查询排名从一开始，结果下标从零开始。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 分治 · 快速选择

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
