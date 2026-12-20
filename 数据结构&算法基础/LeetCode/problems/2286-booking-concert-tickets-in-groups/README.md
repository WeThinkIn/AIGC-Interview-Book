# 2286. 以组为单位订音乐会的门票

[力扣中国站原题](https://leetcode.cn/problems/booking-concert-tickets-in-groups/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

连续购票要求同排相邻，分散购票可跨排，两者都按最早排号和座位号分配，并限制最大排号。

## 用剩余总量和单排最大余量定位购票终点

每排的空位始终是一段后缀。在线段树保存区间空位总数和单排最大空位数。连续购票按最大值找最早能容纳的排，分散购票按总量找到第 k 个空位所在排。

## 为什么成立

连续模式只需在第一排容量足够的位置扣减。分散模式必然耗尽终点之前的所有空位，沿终点到根向上时，将经过的全部左兄弟子树置空即可覆盖此前各排。空区间不会再次被选中，故无需更新其后代。

## Python 3 实现

```python
class BookMyShow:
    def __init__(self, n, m):
        self.m = m
        self.base = 1 << (n - 1).bit_length()
        b = self.base
        self.total = [0] * (2 * b)
        self.peak = [0] * (2 * b)
        self.total[b : b + n] = [m] * n
        self.peak[b : b + n] = [m] * n
        for i in range(b - 1, 0, -1):
            self._pull(i)

    def _pull(self, i):
        self.total[i] = self.total[2 * i] + self.total[2 * i + 1]
        self.peak[i] = max(self.peak[2 * i], self.peak[2 * i + 1])

    def gather(self, k, maxRow):
        if self.peak[1] < k:
            return []
        p = 1
        while p < self.base:
            p *= 2
            if self.peak[p] < k:
                p += 1
        r = p - self.base
        if r > maxRow:
            return []
        start = self.m - self.total[p]
        self.total[p] -= k
        self.peak[p] = self.total[p]
        while p > 1:
            p //= 2
            self._pull(p)
        return [r, start]

    def scatter(self, k, maxRow):
        total, peak = self.total, self.peak
        if total[1] < k:
            return False
        p = 1
        remaining = k
        while p < self.base:
            p *= 2
            if total[p] < remaining:
                remaining -= total[p]
                p += 1
        if p - self.base > maxRow:
            return False
        total[p] -= remaining
        peak[p] = total[p]
        while p > 1:
            if p % 2:
                total[p - 1] = peak[p - 1] = 0
            p //= 2
            self._pull(p)
        return True
```

时间为 初始化 O(n)，两类购票 O(log(n+1))，辅助空间为 O(n)。

## 边界与验证

只在确认终点不超过允许排号后扣减。补齐到二的幂的虚拟排容量为零，不会被查到。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 树状数组 · 线段树 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
