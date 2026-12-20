# 480. 滑动窗口中位数

困难 · 算法 · [原题](https://leetcode.cn/problems/sliding-window-median/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../479/README.md) · [下一题](../481/README.md)

求每个长度为 k 的连续窗口的中位数，偶数长度取中间两数的平均值。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/sliding-window-median/submissions/764051716/) | 49/49 | 165 ms | 45.55% | 38.2 MB | 33.33% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/sliding-window-median/submissions/764147316/) | 49/49 | 412 ms | 10.26% | 29.5 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 双堆按下标延迟删除并定期重建

较小一半放入大根堆，另一半放入小根堆。用长度为 k 的环形数组记录每个有效位置属于哪一堆，移出时只扣有效数目，过期元素到达堆顶再弹出。

### 为什么成立

每次重平衡后左堆持有向上取整的一半有效元素，且左侧不大于右侧。两个堆顶因此给出中间位置。总堆大小超过三倍窗口时过滤过期项，重建之前至少又经历线性于窗口大小的插入。

时间复杂度为 `O(n log(k+1))`，辅助空间为 `O(k)，不计输出`。

### 边界条件

相同的值可用原下标区分。读取堆顶前要清除失效元素，重建能防止单调输入下堆占用随数组长度增长。

### Python 3 · 基础解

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

## 有序数组中的二分删除和插入

将首个窗口排序，每次用二分定位移出元素，删除一份后再二分插入新值。取中间两个位置的平均数。

删除一份旧值与加入一份新值恰好完成窗口多重集合的更新，次序始终有序。奇数长度时两个中间下标相同，偶数长度时分别指向中间两项。

时间为 O(k log k + (n−k)k) 最坏，辅助空间为 O(k)，不含输出。二分查找后仍要搬动数组元素。窗口大时最坏时间不及双堆，适合对照 Python 底层连续内存搬移的实测代价。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

把窗口按大小分成两半，左半比右半至多多一个。用下标区分相等元素，每次插入或删除后把边界元素移动到另一半。取平均前先扩展数值避免溢出。时间 O(n log(k+1))，空间 O(k)。

### C++

```cpp
class Solution {
public:
    vector<double> medianSlidingWindow(vector<int>& nums, int k) {
        using Item = pair<int, int>;
        set<Item> lo, hi;
        vector<double> out;
        for (int i = 0; i < nums.size(); i++) {
            Item v = {nums[i], i};
            if (lo.empty() || v <= *lo.rbegin())
                lo.insert(v);
            else
                hi.insert(v);
            if (i >= k) {
                Item old = {nums[i - k], i - k};
                if (!lo.erase(old)) hi.erase(old);
            }
            while (lo.size() > hi.size() + 1) {
                hi.insert(*lo.rbegin());
                lo.erase(prev(lo.end()));
            }
            while (lo.size() < hi.size()) {
                lo.insert(*hi.begin());
                hi.erase(hi.begin());
            }
            if (i >= k - 1) {
                double a = lo.rbegin()->first;
                out.push_back(k % 2 ? a : (a + hi.begin()->first) / 2);
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public double[] medianSlidingWindow(int[] nums, int k) {
        Comparator<Integer> cmp = (a,
            b) -> nums[a] == nums[b] ? Integer.compare(a, b) : Integer.compare(nums[a], nums[b]);
        TreeSet<Integer> lo = new TreeSet<>(cmp), hi = new TreeSet<>(cmp);
        double[] out = new double[nums.length - k + 1];
        for (int i = 0; i < nums.length; i++) {
            if (lo.isEmpty() || cmp.compare(i, lo.last()) <= 0)
                lo.add(i);
            else
                hi.add(i);
            if (i >= k && !lo.remove(i - k)) hi.remove(i - k);
            while (lo.size() > hi.size() + 1)
                hi.add(lo.pollLast());
            while (lo.size() < hi.size())
                lo.add(hi.pollFirst());
            if (i >= k - 1) {
                double a = nums[lo.last()];
                out[i - k + 1] = k % 2 == 1 ? a : (a + nums[hi.first()]) / 2;
            }
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 648 组、对照解 通过 2 + 648 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
