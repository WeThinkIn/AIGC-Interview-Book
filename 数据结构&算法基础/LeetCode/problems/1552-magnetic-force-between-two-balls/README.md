# 1552. 两球之间的磁力

[力扣中国站原题](https://leetcode.cn/problems/magnetic-force-between-two-balls/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

从不同位置的篮子中选 m 个放球，使任意两球间的最小距离尽量大。

## 二分可行间距并尽早放球

排序后对间距二分。检验时先放最左侧球，每次选第一个距上一球足够远的位置。

## 为什么成立

固定间距下，贪心放下的第 i 个球必不晚于任意合法方案的第 i 个球，所以能容纳的球数最大。满足某个间距也必能满足更小间距。

## Python 3 实现

```python
class Solution:
    def maxDistance(self, position, m):
        position.sort()
        lo, hi = 1, (position[-1] - position[0]) // (m - 1)
        while lo < hi:
            gap = (lo + hi + 1) // 2
            last = position[0]
            used = 1
            for x in position:
                if x - last >= gap:
                    last = x
                    used += 1
                    if used == m:
                        break
            if used >= m:
                lo = gap
            else:
                hi = gap - 1
        return lo
```

时间为 O(n log n+n log D)，D 为位置跨度，辅助空间为 O(n)，由排序使用。

## 边界与验证

总跨度要容纳 m−1 个间隔，可用于收紧上界。寻找最大可行值时中点向上取整。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
