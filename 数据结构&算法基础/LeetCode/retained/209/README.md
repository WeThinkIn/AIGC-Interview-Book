# 209. 长度最小的子数组

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/209/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 对严格递增的前缀和做二分

数组中每个数都为正，因此前缀和严格递增。固定左端后，在前缀和中找第一个达到目标差的右端。如果剩余总和不够则可以结束。时间 O(n log n)，空间 O(n)。前缀和适合需要重复查询区间和的场景。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from bisect import bisect_left
from itertools import accumulate


class Solution:
    def minSubArrayLen(self, target, nums):
        prefix = list(accumulate(nums, initial=0))
        size = len(nums)
        best = size + 1
        hi = size + 1
        for i, current in enumerate(prefix):
            if current + target > prefix[-1]:
                break
            at = bisect_left(prefix, current + target, i + 1, min(hi, i + best))
            if at - i < best:
                best = at - i
            if best == 1:
                break
        return best if best <= size else 0
```
