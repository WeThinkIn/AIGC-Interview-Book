# 239. 滑动窗口最大值

[中国站原题](https://leetcode.cn/problems/sliding-window-maximum/) · 子串 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/sliding-window-maximum/submissions/764032574/)已核对 53/53 个用例。运行时间 169 ms，击败 **87.43%**，内存 34.5 MB，击败 64.08%。 [查看同语言对比](../../官方判题.md)

窗口每次向右移动一格，输出每个长度为 k 的窗口中的最大元素。

## 用递减队列维护尚可能成为最大值的下标

队首移除过期下标。新元素入队前，从尾部删除所有不大于它的值对应的下标。完整窗口出现后，队首下标给出答案。

## 为什么成立

被删去的旧元素不比新元素大，又会更早离开。未来任何包含旧元素的窗口也包含新元素。每个下标只进队一次、出队至多一次。

## Python 3

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums: list[int], k: int) -> list[int]:
        candidates = deque()
        values = []
        for i, x in enumerate(nums):
            if candidates and candidates[0] <= i - k:
                candidates.popleft()
            while candidates and nums[candidates[-1]] <= x:
                candidates.pop()
            candidates.append(i)
            if i >= k - 1:
                values.append(nums[candidates[0]])
        return values
```

时间为 O(n)，辅助空间为 O(k)。

## 对照实现 · 用非递增队列直接保存候选值

新值会淘汰队尾严格比它小的所有数。最旧的元素离开窗口时，只有它和队首相等才需要弹出一个副本。

被淘汰的数更小且更早离开，不可能再成为最大值。队列始终按原顺序保留可能成为最大值的元素，队首就是最大值。

时间为 O(n)，辅助空间为 O(k)。相等的值要保留多份，否则旧副本过期时可能误删新副本。

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        if k == len(nums):
            return [max(nums)]
        window = deque()
        out = []
        for i, x in enumerate(nums):
            if i >= k and window[0] == nums[i - k]:
                window.popleft()
            while window and window[-1] < x:
                window.pop()
            window.append(x)
            if i + 1 >= k:
                out.append(window[0])
        return out
```

## 边界与验证

队里要保存下标才能准确判断过期。相等时留下更新的下标，可以避免长等值段撑满队列。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 和为 K 的子数组](../0560-subarray-sum-equals-k/README.md) · [下一题 · 最小覆盖子串](../0076-minimum-window-substring/README.md)
