# 1326. 灌溉花园的最少水龙头数目

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-taps-to-open-to-water-a-garden/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每个水龙头覆盖以其位置为中心的一段区间，求连续覆盖整个花园所需的最少数量。

## 扫描覆盖边界并延迟选取水龙头

按区间左端点保存最远右端点。扫描已覆盖的前缀，在当前覆盖即将耗尽时才选择能接上且到达最远的区间。

## 为什么成立

任何接续区间都需从当前边界或更早处开始。相同操作次数下选择最远右端点能包含其余选择覆盖的全部前缀，所以不会增加后续用量。

## Python 3 实现

```python
class Solution:
    def minTaps(self, n, ranges):
        reach = [0] * (n + 1)
        for i, r in enumerate(ranges):
            l = max(0, i - r)
            reach[l] = max(reach[l], i + r)
        end = far = count = 0
        for i in range(n):
            far = max(far, reach[i])
            if i == end:
                if far <= i:
                    return -1
                count += 1
                end = far
                if end >= n:
                    return count
        return count
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

两段在端点处相接即可。若边界处最远位置仍未前进，就存在无法覆盖的空隙。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
