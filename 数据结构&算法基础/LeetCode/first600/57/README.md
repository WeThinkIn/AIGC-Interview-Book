# 57. 插入区间

中等 · 算法 · [原题](https://leetcode.cn/problems/insert-interval/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../56/README.md) · [下一题](../58/README.md)

在按起点排序且互不重叠的闭区间中插入新区间，并合并相交部分。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/insert-interval/submissions/764034764/) | 158/158 | 1 ms | 41.27% | 21.2 MB | 32.10% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/insert-interval/submissions/764041173/) | 158/158 | 0 ms | 100.00% | 21.2 MB | 23.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先保留左侧，再合并重叠段

先输出所有完全在新区间左侧的区间。接着只要下一段的起点没有越过当前右端，就扩展合并区间。最后输出剩余右侧区间。

### 为什么成立

原区间已经有序且互斥，能被新区间连接的区间只能形成连续的一段。遇到第一个起点大于当前右端的区间后，更后面的区间也都不相交。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不含输出`。

### 边界条件

闭区间共用端点时也要合并。空输入应返回只含新区间的列表。

### Python 3 · 基础解

```python
class Solution:
    def insert(
        self, intervals: list[list[int]], newInterval: list[int]
    ) -> list[list[int]]:
        lo, hi = newInterval
        result = []
        i, n = 0, len(intervals)
        while i < n and intervals[i][1] < lo:
            result.append(intervals[i])
            i += 1
        while i < n and intervals[i][0] <= hi:
            a, b = intervals[i]
            lo, hi = min(a, lo), max(b, hi)
            i += 1
        result.append([lo, hi])
        result.extend(intervals[j] for j in range(i, n))
        return result
```

## 二分定位重叠区间

对右端点找第一个不小于新区间左界的位置，对左端点找第一个大于新区间右界的位置。只需合并这两个位置之间的部分。

原区间互斥且有序，两种端点都递增。两次二分之外的元素必然在新区间一侧，中间的每一项都相交，因此合并端点只需检查首尾。

时间为 O(log n + k)，k 是输出区间数，辅助空间为 O(k)，含切片。相接的闭区间需要合并。两次二分落到同一处时只插入，后缀切片会临时占用空间。

### Python 3 · 对照解

```python
from bisect import bisect_left, bisect_right
from operator import itemgetter


class Solution:
    def insert(self, intervals, newInterval):
        a, b = newInterval
        i = bisect_left(intervals, a, key=itemgetter(1))
        j = bisect_right(intervals, b, lo=i, key=itemgetter(0))
        if i < j:
            a = min(a, intervals[i][0])
            b = max(b, intervals[j - 1][1])
        out = intervals[:i]
        out.append([a, b])
        out.extend(intervals[j:])
        return out
```

## C++ 与 Java 的实现细节

已排序且互不重叠的区间天然分成左侧、相交、右侧三段。扫描时边合并边扩展新右端点，无需重排。时间 O(n)，结果和缓冲空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> insert(vector<vector<int>>& intervals, vector<int>& newInterval) {
        vector<vector<int>> out;
        int i = 0, n = intervals.size(), a = newInterval[0], b = newInterval[1];
        while (i < n && intervals[i][1] < a) out.push_back(intervals[i++]);
        while (i < n && intervals[i][0] <= b) {
            a = min(a, intervals[i][0]);
            b = max(b, intervals[i][1]);
            i++;
        }
        out.push_back({a, b});
        out.insert(out.end(), intervals.begin() + i, intervals.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[][] insert(int[][] intervals, int[] newInterval) {
        int n = intervals.length, i = 0, pos = 0, a = newInterval[0], b = newInterval[1];
        int[][] out = new int[n + 1][];
        while (i < n && intervals[i][1] < a) out[pos++] = intervals[i++];
        while (i < n && intervals[i][0] <= b) {
            a = Math.min(a, intervals[i][0]);
            b = Math.max(b, intervals[i][1]);
            i++;
        }
        out[pos++] = new int[] {a, b};
        while (i < n) out[pos++] = intervals[i++];
        return Arrays.copyOf(out, pos);
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
