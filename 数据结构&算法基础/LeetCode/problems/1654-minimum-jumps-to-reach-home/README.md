# 1654. 到家的最少跳跃次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-jumps-to-reach-home/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每次可向前跳 a 或向后跳 b，不能连续后跳，避开禁点并用最少步数到达目标。

## 把上一步方向纳入数轴最短路状态

按位置和上一步是否后跳做广度优先搜索。在目标与最远禁点之外额外保留前后各一次跳跃的余量，避免无界扩展。

## 为什么成立

当 a≥b 时，两次后跳之间的前跳至少抵消其中一次后跳，超过目标 b 后就不能回来。当 a<b 时，若路径峰值高于上界，峰顶前必有连续两次前跳或可沿前后交替段回溯到这样一对。将前前后改成前后前，落点仍高于禁点且终点一致，可压低过高峰值。每条边代价为一步，按层首次命中即最短。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimumJumps(self, forbidden, a, b, x):
        blocked = set(forbidden)
        high = max(max(forbidden) + a, x) + b
        seen = {(0, False)}
        q = deque([(0, False, 0)])
        while q:
            pos, back, dist = q.popleft()
            if pos == x:
                return dist
            for nxt, rev in ((pos + a, False), (pos - b, True)):
                if rev and back:
                    continue
                if 0 <= nxt <= high and nxt not in blocked and (nxt, rev) not in seen:
                    seen.add((nxt, rev))
                    q.append((nxt, rev, dist + 1))
        return -1
```

时间为 O(B+f) 期望，B 为搜索上界，f 为禁点数，辅助空间为 O(B+f)。

## 边界与验证

同一位置由前跳到达时还有后跳机会，两种状态不能混为一谈。目标为零时无需移动。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
