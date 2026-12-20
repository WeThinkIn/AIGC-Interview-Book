# 1681. 最小不兼容性

[力扣中国站原题](https://leetcode.cn/problems/minimum-incompatibility/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

将数组平均分成 k 组，每组内值不得重复，求各组最大最小差之和的最小值。

## 固定最小剩余项并消除等值分组对称性

按值排序后用掩码表示未分组下标。每轮强制拿最小剩余元素组成下一组，对相同值只考虑其中一份，枚举其余不同值并递归。

## 为什么成立

分组的先后不影响代价，包含最小剩余值的那组总能排在最前。同值副本互换后每组取值及代价不变，因此仅保留一个代表不会漏掉最优分配。

## Python 3 实现

```python
from itertools import combinations
from functools import lru_cache
from collections import Counter


class Solution:
    def minimumIncompatibility(self, nums, k):
        n = len(nums)
        if max(Counter(nums).values()) > k:
            return -1
        if n == k:
            return 0
        width = n // k
        a = sorted(nums)

        @lru_cache(None)
        def solve(remaining):
            if not remaining:
                return 0
            available = {}
            for i, x in enumerate(a):
                if remaining >> i & 1:
                    available.setdefault(x, 1 << i)
            if len(available) < width:
                return 10**9
            values = list(available)
            first = values[0]
            best = 10**9
            for group in combinations(values[1:], width - 1):
                mask = available[first] + sum(available[v] for v in group)
                diff = group[-1] - first
                if diff < best:
                    best = min(best, diff + solve(remaining ^ mask))
            return best

        value = solve((1 << n) - 1)
        return value if value < 10**9 else -1
```

时间为 O(n·3ⁿ) 最坏，辅助空间为 O(2ⁿ+n²)。

## 边界与验证

某个值出现超过 k 次必定无解。单元素一组时所有组的差值都是零。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
