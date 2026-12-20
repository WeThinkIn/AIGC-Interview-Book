# 2260. 必须拿起的最小连续卡牌数

[力扣中国站原题](https://leetcode.cn/problems/minimum-consecutive-cards-to-pick-up/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

找出包含至少两张相同卡牌的最短连续区间长度。

## 记录每种牌最近一次出现的位置

从左向右扫描，每遇到重复牌面就与该牌面上一次出现的位置组成区间，更新最小长度后覆盖旧记录。

## 为什么成立

固定右端点时，最靠右的同值左端点给出最短区间。任一包含同值对的更大区间都可收缩到它的一对端点，故这些候选中包含全局最优解。

## Python 3 实现

```python
class Solution:
    def minimumCardPickup(self, cards):
        last = {}
        best = len(cards) + 1
        for i, x in enumerate(cards):
            if x in last:
                best = min(best, i - last[x] + 1)
                if best == 2:
                    return 2
            last[x] = i
        return best if best <= len(cards) else -1
```

时间为 O(n)，辅助空间为 O(d)，d 为不同牌面数。

## 边界与验证

长度要把两端都算入，遇到长度二即可停止。没有重复值时返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
