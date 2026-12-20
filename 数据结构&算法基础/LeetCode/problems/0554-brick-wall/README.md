# 554. 砖墙

[力扣中国站原题](https://leetcode.cn/problems/brick-wall/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/brick-wall/submissions/764161361/)已核对 89/89 个用例。运行时间 8 ms，击败 **62.95%**，内存 22.7 MB，击败 14.76%。 [查看同语言对比](../../官方判题.md)

用一条竖线穿过砖墙，从内部砖缝经过的行不计，求最少穿砖数。

## 统计内部砖缝的横坐标

逐行累积砖宽，记录每个内部边界的出现次数，再用总行数减去最多对齐的边界数。

## 为什么成立

每行的前缀和严格递增，给定坐标每行最多贡献一条砖缝。在砖缝之外画线会穿过所有行，因此选择频次最大的内部边界即可。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def leastBricks(self, wall):
        cuts = Counter()
        for row in wall:
            pos = 0
            for i in range(len(row) - 1):
                pos += row[i]
                cuts[pos] += 1
        return len(wall) - max(cuts.values(), default=0)
```

时间为 O(B)，B 为砖块总数，辅助空间为 O(d)，d 为不同内部接缝坐标数。

## 对照实现 · 用累计宽度流统计内部砖缝

每行略去最后一块后求累计宽度，把所有行得到的内部砖缝位置串成一个迭代流并统计频次。

每行砖宽严格为正，同一横坐标在该行最多出现一次。最高频次就是竖线能同时经过的最多内部砖缝，减去这些行就得到穿砖数。

时间为 O(B) 期望时间，B 为砖块数，辅助空间为 O(u+w)，u 为不同缝位置数，w 为行内最大砖数。不包含外墙两侧。所有行都只有一块砖时没有内部缝，默认频次为零。

```python
from collections import Counter
from itertools import accumulate, chain


class Solution:
    def leastBricks(self, wall):
        counts = Counter(chain.from_iterable(accumulate(row[:-1]) for row in wall))
        return len(wall) - max(counts.values(), default=0)
```

## 边界与验证

不能利用左右外边界。所有行都没有内部砖缝时，答案等于行数。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
