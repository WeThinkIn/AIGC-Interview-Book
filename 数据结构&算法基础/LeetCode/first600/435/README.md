# 435. 无重叠区间

中等 · 算法 · [原题](https://leetcode.cn/problems/non-overlapping-intervals/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../434/README.md) · [下一题](../436/README.md)

删除尽可能少的区间，使保留下来的区间互不重叠。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/non-overlapping-intervals/submissions/764049350/) | 60/60 | 96 ms | 39.42% | 48.2 MB | 42.11% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/non-overlapping-intervals/submissions/764146869/) | 60/60 | 72 ms | 80.58% | 48.3 MB | 25.44% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 优先保留结束最早的区间

按右端点升序处理。只要当前区间的起点不早于上一个保留区间的终点就接纳，否则把它计为一次删除。

### 为什么成立

任一最优安排的首段都能换成结束最早的可选区间而不妨碍后续安排。反复使用该交换就能得到保留数量最大的集合。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)，用于排序`。

### 边界条件

端点接触允许并存。排序会修改输入顺序。

### Python 3 · 基础解

```python
class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=lambda p: p[1])
        last = float("-inf")
        removed = 0
        for l, r in intervals:
            if l < last:
                removed += 1
            else:
                last = r
        return removed
```

## 以右端点为排序键统计能保留的区间

按结束时间从早到晚排列，先选最早结束的区间，再从剩余区间中选择起点不早于上次结束时间的区间。

任意最优集合的第一个区间都可替换为最早结束者，其他区间仍能保留。对剩余可用区间递归应用这一结论，保留数最大。

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。只在端点相接的两个区间可以同时保留。题目保证输入非空。

### Python 3 · 对照解

```python
from operator import itemgetter


class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=itemgetter(1))
        end = intervals[0][1]
        kept = 1
        for i in range(1, len(intervals)):
            a, b = intervals[i]
            if a >= end:
                kept += 1
                end = b
        return len(intervals) - kept
```

## C++ 与 Java 的实现细节

先按右端点升序排序。每次优先保留结束最早的可用区间，给后续留下最多选择。端点接触不冲突。时间 O(n log n)，原数组重排，C++ 排序栈 O(log n)，Java 对象排序可用 O(n) 缓冲。

### C++

```cpp
class Solution {
public:
    int eraseOverlapIntervals(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end(),
             [](const auto& a, const auto& b) { return a[1] < b[1]; });
        int end = INT_MIN, ans = 0;
        for (auto& p : intervals)
            if (p[0] < end)
                ans++;
            else
                end = p[1];
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int eraseOverlapIntervals(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[1], b[1]));
        int end = Integer.MIN_VALUE, ans = 0;
        for (int[] p : intervals)
            if (p[0] < end)
                ans++;
            else
                end = p[1];
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 65 组、对照解 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
