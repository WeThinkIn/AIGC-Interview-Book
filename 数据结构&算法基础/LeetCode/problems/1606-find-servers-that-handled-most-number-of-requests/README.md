# 1606. 找到处理最多请求的服务器

[力扣中国站原题](https://leetcode.cn/problems/find-servers-that-handled-most-number-of-requests/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按请求序号指定起始服务器，依次循环查找空闲机器，求最终处理请求数最多的服务器编号。

## 用循环顺序中的下一次编号排列空闲服务器

忙碌堆按结束时间排序。服务器 s 在请求 i 到来时释放，就将 i+(s−i) mod k 作为它的空闲堆键值。弹出最小键，再取模得到机器编号。

## 为什么成立

空闲堆中的键代表从当前请求序号起第一次遇到该机器的位置。每轮至多有一个键等于 i，若存在必被取走，所以未选机器的键到下一轮仍然有效。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def busiestServers(self, k, arrival, load):
        available = list(range(k))
        busy = []
        counts = [0] * k
        for i, (start, duration) in enumerate(zip(arrival, load)):
            while busy and busy[0][0] <= start:
                _, server = heappop(busy)
                heappush(available, i + (server - i) % k)
            if not available:
                continue
            server = heappop(available) % k
            counts[server] += 1
            heappush(busy, (start + duration, server))
        best = max(counts)
        return [i for i, v in enumerate(counts) if v == best]
```

时间为 O(k+n log(k+1))，辅助空间为 O(k)。

## 边界与验证

在请求到达时刻恰好结束的任务可以释放。没有空闲服务器就丢弃请求，后面的请求编号仍按原序列计算。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 有序集合 · 模拟 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
