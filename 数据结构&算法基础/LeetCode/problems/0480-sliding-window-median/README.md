# 480. 滑动窗口中位数

[力扣中国站原题](https://leetcode.cn/problems/sliding-window-median/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/sliding-window-median/submissions/764051716/)已核对 49/49 个用例。运行时间 165 ms，击败 **45.55%**，内存 38.2 MB，击败 33.33%。 [查看同语言对比](../../官方判题.md)

求每个长度为 k 的连续窗口的中位数，偶数长度取中间两数的平均值。

## 双堆按下标延迟删除并定期重建

较小一半放入大根堆，另一半放入小根堆。用长度为 k 的环形数组记录每个有效位置属于哪一堆，移出时只扣有效数目，过期元素到达堆顶再弹出。

## 为什么成立

每次重平衡后左堆持有向上取整的一半有效元素，且左侧不大于右侧。两个堆顶因此给出中间位置。总堆大小超过三倍窗口时过滤过期项，重建之前至少又经历线性于窗口大小的插入。

## Python 3 实现

```python
from heapq import heappush, heappop, heapify


class Solution:
    def medianSlidingWindow(self, nums, k):
        low, high = [], []
        where = [False] * k
        size = 0
        answer = []

        def prune(heap, bound):
            while heap and heap[0][1] < bound:
                heappop(heap)

        for i, x in enumerate(nums):
            first = i - k + 1
            if i >= k:
                size -= where[i % k]
                prune(low, first)
                prune(high, first)
            if not low or x >= -low[0][0]:
                heappush(high, (x, i))
                where[i % k] = False
            else:
                heappush(low, (-x, i))
                size += 1
                where[i % k] = True
            target = (min(i + 1, k) + 1) // 2
            while size < target:
                v, j = heappop(high)
                heappush(low, (-v, j))
                where[j % k] = True
                size += 1
                prune(high, first)
            while size > target:
                v, j = heappop(low)
                heappush(high, (-v, j))
                where[j % k] = False
                size -= 1
                prune(low, first)
            if i + 1 >= k:
                answer.append(-low[0][0] if k % 2 else (high[0][0] - low[0][0]) / 2)
            if len(low) + len(high) > 3 * k:
                low[:] = [p for p in low if p[1] >= first]
                high[:] = [p for p in high if p[1] >= first]
                heapify(low)
                heapify(high)
        return answer
```

时间为 O(n log(k+1))，辅助空间为 O(k)，不计输出。

## 对照实现 · 有序数组中的二分删除和插入

将首个窗口排序，每次用二分定位移出元素，删除一份后再二分插入新值。取中间两个位置的平均数。

删除一份旧值与加入一份新值恰好完成窗口多重集合的更新，次序始终有序。奇数长度时两个中间下标相同，偶数长度时分别指向中间两项。

时间为 O(k log k + (n−k)k) 最坏，辅助空间为 O(k)，不含输出。二分查找后仍要搬动数组元素。窗口大时最坏时间不及双堆，适合对照 Python 底层连续内存搬移的实测代价。

```python
from bisect import bisect_left, insort


class Solution:
    def medianSlidingWindow(self, nums, k):
        window = sorted(nums[:k])
        left = (k - 1) // 2
        right = k // 2
        ans = [(window[left] + window[right]) / 2]
        for i in range(k, len(nums)):
            window.pop(bisect_left(window, nums[i - k]))
            insort(window, nums[i])
            ans.append((window[left] + window[right]) / 2)
        return ans
```

## 边界与验证

相同的值可用原下标区分。读取堆顶前要清除失效元素，重建能防止单调输入下堆占用随数组长度增长。

本地通过 2 组公开输入和 648 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 树堆 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
