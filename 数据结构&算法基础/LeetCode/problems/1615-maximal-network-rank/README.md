# 1615. 最大网络秩

[力扣中国站原题](https://leetcode.cn/problems/maximal-network-rank/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

求任意两座城市关联的不同道路数量的最大值，连接两城的道路只计一遍。

## 只检查最大度数和的城市对是否全都相连

先拿到最大的两个度数以及达到这个和的城市对数量，再统计这些城市对中实际存在的道路条数。

## 为什么成立

两城的网络秩是度数和减去直连边的指示量。若有最大和的城市对没有直连边，就达到理论上界。若它们全部相连，最大秩比上界少一，其余城市对也不会超过此值。

## Python 3 实现

```python
from heapq import nlargest


class Solution:
    def maximalNetworkRank(self, n, roads):
        deg = [0] * n
        for u, v in roads:
            deg[u] += 1
            deg[v] += 1
        b, a = nlargest(2, deg)
        edges = sum(deg[u] + deg[v] == a + b for u, v in roads)
        count = deg.count(b)
        pairs = count * (count - 1) // 2 if a == b else count * deg.count(a)
        return a + b - int(edges == pairs)
```

时间为 O(n+e)，辅助空间为 O(n)。

## 边界与验证

最大度唯一时要和所有次大度城市配对，最大度并列则用组合数。无道路时也适用。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
