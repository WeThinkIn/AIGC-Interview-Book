# 3943. 递增后的数对数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-pairs-after-increment/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

在第二个数组上做区间加法，穿插查询两个数组中元素和等于指定值的下标对数。

## 分块保存基础频数与整块增量

把第二个数组分成约根号长度的块，每块维护原值的频数表与统一偏移。整块覆盖只改偏移，边缘零散部分更新原值后重建该块频数。查询时遍历第一个数组的不同值，在每个块查补数。

## 为什么成立

块内真实值等于基础值加统一增量，故总和为 T 的匹配恰好对应基础值 T−偏移−第一个数。每个位置只属于一个块，按次数相乘覆盖所有下标对。

## Python 3 实现

```python
from collections import Counter
from math import isqrt


class Solution:
    def numberOfPairs(self, nums1, nums2, queries):
        n = len(nums2)
        width = max(1, 2 * isqrt(n))
        blocks = [nums2[i : i + width] for i in range(0, n, width)]
        offset = [0] * len(blocks)
        freq = [dict(Counter(block)) for block in blocks]
        first = list(Counter(nums1).items())
        answer = []
        for op in queries:
            if op[0] == 1:
                _, x, y, add = op
                for b in range(x // width, y // width + 1):
                    row = blocks[b]
                    start = b * width
                    l = max(0, x - start)
                    r = min(len(row), y - start + 1)
                    if l == 0 and r == len(row):
                        offset[b] += add
                    else:
                        row[l:r] = [v + add for v in row[l:r]]
                        freq[b] = dict(Counter(row))
            else:
                total = 0
                for delta, hist in zip(offset, freq):
                    goal = op[1] - delta
                    for x, count in first:
                        total += hist.get(goal - x, 0) * count
                answer.append(total)
        return answer
```

时间为 期望 O(n+q√n)，辅助空间为 O(n)。

## 边界与验证

题目限制第一个数组最多五个元素，查询才能保持根号复杂度。局部增加时不要把整块偏移再写回基础值。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 分治 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
