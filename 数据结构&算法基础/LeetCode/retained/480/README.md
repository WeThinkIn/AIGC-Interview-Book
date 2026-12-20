# 480. 滑动窗口中位数

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/480/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用树状数组按累计频数找中位数

用有序去重后的下标表示数值，树状数组记录窗口内的出现次数。每次平移只改两处频数，按二进制位寻找前缀频数刚好达到目标秩的最小位置，重复值自然占据连续的秩。设不同值有 d 个，期望时间 O(n log(d+1))，辅助空间 O(d)，不含输出。

该 Python 3 版本已通过 2 组公开样例和 648 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def medianSlidingWindow(self, nums, k):
        ordered = sorted(set(nums))
        size = len(ordered)
        rank = {x: i for i, x in enumerate(ordered, 1)}
        tree = [0] * (size + 1)
        step = 1 << (size.bit_length() - 1)

        def update(i, delta):
            while i <= size:
                tree[i] += delta
                i += i & -i

        def kth(want):
            bit = step
            at = 0
            while bit:
                nxt = at + bit
                if nxt <= size and tree[nxt] < want:
                    at = nxt
                    want -= tree[at]
                bit >>= 1
            return ordered[at]

        ans = []
        a, b = (k + 1) // 2, k // 2 + 1
        for i, x in enumerate(nums):
            update(rank[x], 1)
            if i >= k:
                update(rank[nums[i - k]], -1)
            if i >= k - 1:
                first = kth(a)
                ans.append(first if a == b else (first + kth(b)) / 2)
        return ans
```
