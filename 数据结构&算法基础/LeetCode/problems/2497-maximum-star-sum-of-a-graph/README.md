# 2497. 图中最大星和

[力扣中国站原题](https://leetcode.cn/problems/maximum-star-sum-of-a-graph/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从无向图选一个中心和至多 k 个与它直接相连的节点，求所选节点值之和的最大值。

## 每个中心只保留最大的 k 个正邻居

为每个中心维护一个容量为 k 的小根堆。扫描每条边的两个方向，把对端的正值尝试加入堆，超过容量时只保留更大的值。最后比较各中心本身加堆内和。

## 为什么成立

中心固定后，选取任意邻居都不会影响其他邻居的资格。非正节点不会改善结果，而未选的更大正值可以替换已选的较小值，故只需前 k 大正权。

## Python 3 实现

```python
from heapq import heappush, heapreplace


class Solution:
    def maxStarSum(self, vals, edges, k):
        if k == 0:
            return max(vals)
        tops = [[] for _ in vals]
        for a, b in edges:
            for i, x in ((a, vals[b]), (b, vals[a])):
                if x <= 0:
                    continue
                heap = tops[i]
                if len(heap) < k:
                    heappush(heap, x)
                elif x > heap[0]:
                    heapreplace(heap, x)
        return max(x + sum(q) for x, q in zip(vals, tops))
```

时间为 O(n + m log(k+1))，辅助空间为 O(n + min(m,nk))。

## 边界与验证

允许不选邻居。全图都是负数时仍必须保留一个中心，结果是最大的节点值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 图 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
