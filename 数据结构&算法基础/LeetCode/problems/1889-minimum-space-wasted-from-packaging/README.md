# 1889. 装包裹的最小浪费空间

[力扣中国站原题](https://leetcode.cn/problems/minimum-space-wasted-from-packaging/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

只能向一家供应商选箱子，每种箱子数量无限，求装完全部包裹的最小浪费空间。

## 按箱子尺寸批量分配已排序包裹

先按体积排序包裹。逐个供应商按箱型从小到大，在还未分配的尾段二分本箱型能装的最后范围，批量累计箱子体积。

## 为什么成立

箱型不限数量，每个包裹独立选择最小合适箱子就能使总体积最小。升序处理时，首次能装入它的箱子正是该选择。包裹总量固定，最小箱子总体积减它就是最小浪费。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def minWastedSpace(self, packages, boxes):
        a = sorted(packages)
        best = float("inf")
        for sizes in boxes:
            if max(sizes) < a[-1]:
                continue
            total = i = 0
            for x in sorted(sizes):
                j = bisect_right(a, x, i)
                total += x * (j - i)
                i = j
                if i == len(a) or total >= best:
                    break
            if i == len(a):
                best = min(best, total)
        return -1 if best == float("inf") else (best - sum(a)) % 1000000007
```

时间为 O(n log n+B log(B+1)+B log(n+1))，B 为各商家箱型总数，辅助空间为 O(n+B)。

## 边界与验证

有包裹超过供应商最大箱型时跳过该商家。所有商家都不行才返回负一，比较实际总量后再取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
