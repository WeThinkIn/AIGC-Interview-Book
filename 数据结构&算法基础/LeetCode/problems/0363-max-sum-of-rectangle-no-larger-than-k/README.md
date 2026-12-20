# 363. 矩形区域不超过 K 的最大数值和

[力扣中国站原题](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/submissions/764159201/)已核对 36/36 个用例。运行时间 254 ms，击败 **98.26%**，内存 20 MB，击败 38.26%。 [查看同语言对比](../../官方判题.md)

求非空子矩形中不超过 k 的最大元素和。

## 压缩短边，按前缀和排名找后继

枚举短边上的两条边界，把它们之间的值按长边压缩。扫描一维前缀和 s，在已出现的前缀中找不小于 s−k 的最小值。排序后用位集记录已出现的排名。

## 为什么成立

区间和 s−p 不超过 k 等价于 p 至少为 s−k，最小的可用 p 给出当前最大合法值。移掉小于下界的所有位后，最低置位即为最小可行排名。

## Python 3 实现

```python
from bisect import bisect_left
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for top in range(len(rows)):
            totals = [0] * w
            for bottom in range(top, len(rows)):
                totals = [a + b for a, b in zip(totals, rows[bottom])]
                sums = list(accumulate(totals, initial=0))
                order = sorted(sums)
                seen = 0
                for s in sums:
                    j = bisect_left(order, s - k)
                    avail = seen >> j
                    if avail:
                        v = s - order[j + (avail & -avail).bit_length() - 1]
                        if v == k:
                            return k
                        if v > best:
                            best = v
                    seen |= 1 << bisect_left(order, s)
        return best
```

时间为 O(a²b log(b+1))，a、b 分别为短边和长边，按题设百位掩码计，辅助空间为 不转置时 O(b)，转置时 O(ab)。

## 对照实现 · 先求无上界的最大段和，再按需查询有序前缀

把两条短边界之间的区域压成一维数组，先求无上界的最大子数组和。上界不可能改善答案或无约束最优已经合格时，省去有序前缀查询。

当最大段和超过 k 时，对每个右端需要找不小于当前前缀减 k 的最小旧前缀。二分正好定位这个候选，先查再插保证区间非空。

时间为 最坏 O(a²b²)，a 为短边，b 为长边，辅助空间为 O(b)，需要转置时另用 O(ab)。有序列表插入需要移动元素，最坏时间高于主版。对较多区间可直接剪枝的输入可以减少查找。

```python
from bisect import bisect_left, insort
from itertools import accumulate


class Solution:
    def maxSumSubmatrix(self, matrix, k):
        rows = matrix if len(matrix) <= len(matrix[0]) else list(zip(*matrix))
        w = len(rows[0])
        best = float("-inf")
        for i in range(len(rows)):
            sums = [0] * w
            for j in range(i, len(rows)):
                sums = [a + b for a, b in zip(sums, rows[j])]
                cur = peak = sums[0]
                for x in sums[1:]:
                    cur = x + cur if cur > 0 else x
                    if cur > peak:
                        peak = cur
                if peak <= best:
                    continue
                if peak <= k:
                    best = peak
                else:
                    order = [0]
                    for total in accumulate(sums):
                        p = bisect_left(order, total - k)
                        if p < len(order) and total - order[p] > best:
                            best = total - order[p]
                            if best == k:
                                return k
                        insort(order, total)
                if best == k:
                    return k
        return best
```

## 边界与验证

先查询再记录本次前缀，以免选到空区间。题设长边至多一百，所以位集至多一百零一位。若矩阵高于宽，转置可减少枚举次数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
