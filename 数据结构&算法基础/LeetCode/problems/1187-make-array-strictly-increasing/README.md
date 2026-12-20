# 1187. 使数组严格递增

[力扣中国站原题](https://leetcode.cn/problems/make-array-strictly-increasing/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

允许使用第二个数组里的值替换第一个数组的元素，求使第一个数组严格递增的最少操作数。

## 保留末值与替换次数都不被支配的前缀状态

对每个可行前缀维护末值与最少替换次数。可行时保留当前值，或从排序去重后的备选表找严格大于末值的最小值。按末值递增扫描，删除不会节省操作的更大末值。

## 为什么成立

相同成本下，较小的末值允许更多后续选择。同一前缀替换为更大候选不会更便宜，故只需取第一个更大值。若一个状态末值更小且费用不高，它可以覆盖另一个状态的全部后继。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def makeArrayIncreasing(self, arr1, arr2):
        pool = sorted(set(arr2))
        states = {-1: 0}
        for x in arr1:
            nxt = {}
            best = len(arr1) + 1
            for last, cost in states.items():
                if last < x and cost < best:
                    best = cost
                i = bisect_right(pool, last)
                if i < len(pool):
                    y = pool[i]
                    if cost + 1 < nxt.get(y, len(arr1) + 1):
                        nxt[y] = cost + 1
            if best <= len(arr1):
                nxt[x] = min(best, nxt.get(x, best))
            if not nxt:
                return -1
            states = {}
            low = len(arr1) + 1
            for value in sorted(nxt):
                if nxt[value] < low:
                    low = nxt[value]
                    states[value] = low
        return min(states.values())
```

时间为 O(m log(m+1)+n·m log(m+1))，辅助空间为 O(m)，m 为第二数组长度。

## 边界与验证

题目数值非负，负一作为空前缀的末值。某一轮没有可行前缀时立即返回负一。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
