# 1851. 包含每个查询的最小区间

[力扣中国站原题](https://leetcode.cn/problems/minimum-interval-to-include-each-query/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

对每个查询点返回包含它的最短闭区间长度，没有则返回负一。

## 按查询点递增加入区间并淘汰过期堆顶

把区间按左端点排序，按查询点升序加入所有已经开始的区间。用长度为第一关键字的小根堆存放候选，仅在堆顶已结束时删除。

## 为什么成立

所有可能覆盖当前点的区间均已入堆。右端点小于当前点的区间以后也无法覆盖，删除安全。清理后只要堆顶存在，它就是所有覆盖区间中长度最小的一个。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def minInterval(self, intervals, queries):
        a = sorted(intervals)
        heap = []
        ans = {}
        i = 0
        for x in sorted(set(queries)):
            while i < len(a) and a[i][0] <= x:
                l, r = a[i]
                heappush(heap, (r - l + 1, r))
                i += 1
            while heap and heap[0][1] < x:
                heappop(heap)
            ans[x] = heap[0][0] if heap else -1
        return [ans[x] for x in queries]
```

时间为 O(n log(n+1)+q log(q+1))，辅助空间为 O(n+q)。

## 边界与验证

闭区间的长度要加一，右端等于查询点时仍有效。重复查询共用同一答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序 · 扫描线

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
