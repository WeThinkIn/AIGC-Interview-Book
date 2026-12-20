# LCP 57. 打地鼠

[力扣中国站原题](https://leetcode.cn/problems/ZbAuEH/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

锤子从三乘三方格的中心出发，每秒至多移动一格，求最多能击中的地鼠数。

## 只检查最近四秒，较早事件合成一个最大值

将地鼠按出现时刻排序，以最后击中的事件为状态。相隔至少四秒的两个事件一定能够衔接，统一维护它们的最优前缀值。其余事件按曼哈顿距离判断。

## 为什么成立

方格的直径为四，同一时刻至多有九个不同位置，因此每个事件只需逐个检查不到四秒的至多三十六个候选。每个可行方案都能按最后两次敲击拆成一条合法转移。

## Python 3 实现

```python
class Solution:
    def getMaximumNumber(self, moles):
        events = sorted(moles)
        best = [0] * len(events)
        prefix = 0
        first = 0
        for i, (time, x, y) in enumerate(events):
            while first < i and events[first][0] + 4 <= time:
                prefix = max(prefix, best[first])
                first += 1
            if time < abs(x - 1) + abs(y - 1):
                continue
            prev = prefix
            for j in range(first, i):
                t, a, b = events[j]
                if best[j] > prev and abs(x - a) + abs(y - b) <= time - t:
                    prev = best[j]
            best[i] = prev + 1
        return max(best, default=0)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

第零秒只能敲击中心的地鼠。同秒不同位置的距离至少为一，不能连续计分。

本地通过 3 组公开输入和 121 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
