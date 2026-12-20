# 56. 合并区间

中等 · 算法 · [原题](https://leetcode.cn/problems/merge-intervals/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../55/README.md) · [下一题](../57/README.md)

将所有重叠的闭区间合并，使结果区间互不重叠且覆盖范围保持不变。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764027433/) | 172/172 | 8 ms | 39.52% | 23 MB | 15.73% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764032068/) | 172/172 | 3 ms | 90.40% | 22.1 MB | 76.34% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764169881/) | 172/172 | 8 ms | 34.13% | 23.4 MB | 60.37% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764169921/) | 172/172 | 8 ms | 73.99% | 48.6 MB | 13.41% |

</div>

## 按左端排序后只与最后一段比较

先按起点排序。下一段起点大于最后一段终点时新开一段，否则将终点更新为两者较大者。

### 为什么成立

后续起点单调不减。某个区间一旦与当前段分离，它之前的所有已完成区间都不可能再与新输入相交，因此只需检查最后一段。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

闭区间 [1,4] 和 [4,7] 共享端点，应合为一段。排序会改变输入次序，Python 排序还会使用临时空间。

### Python 3 · 基础解

```python
class Solution:
    def merge(self, intervals: list[list[int]]) -> list[list[int]]:
        intervals.sort()
        result = []
        for start, end in intervals:
            if not result or start > result[-1][1]:
                result.append([start, end])
            elif end > result[-1][1]:
                result[-1][1] = end
        return result
```

## 只按起点排序并复用区间

按起点排序后，让变量 last 指向当前合并区间，直接更新它的右端点。另一个区间出现时才追加新对象的引用。

起点递增意味着未来区间无法跨过一个已经断开的空隙。只需要与最后一个区间比较。

时间为 O(n log n)，辅助空间为 O(n) 排序缓冲。直接复用输入中的子列表，原数据会改变。若调用方需要保留原始区间，应在调用前复制。

### Python 3 · 对照解

```python
from operator import itemgetter


class Solution:
    def merge(self, intervals):
        intervals.sort(key=itemgetter(0))
        last = intervals[0]
        result = [last]
        for seg in intervals:
            if seg[0] > last[1]:
                last = seg
                result.append(last)
            elif seg[1] > last[1]:
                last[1] = seg[1]
        return result
```

## C++ 与 Java 的实现细节

按左端排序后只需尝试把当前区间并入最后一个已合并区间。两个闭区间端点重合也要合并。时间 O(n log n)，结果最多占 O(n) 空间。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end());
        vector<vector<int>> out;
        for (auto& row : intervals) {
            if (out.empty() || out.back()[1] < row[0])
                out.push_back(row);
            else
                out.back()[1] = max(out.back()[1], row[1]);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[][] merge(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[0], b[0]));
        int size = 0;
        for (int[] row : intervals) {
            if (size == 0 || intervals[size - 1][1] < row[0])
                intervals[size++] = row;
            else
                intervals[size - 1][1] = Math.max(intervals[size - 1][1], row[1]);
        }
        return Arrays.copyOf(intervals, size);
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
