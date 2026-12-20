# 56. 合并区间

Hot 100 · 第 14 题 · 普通数组

中等 · 算法 · [原题](https://leetcode.cn/problems/merge-intervals/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [C++ 优化实例](../优化实例.md#change-56) · [上一题](../53/README.md) · [下一题](../189/README.md)

将所有重叠的闭区间合并，使结果区间互不重叠且覆盖范围保持不变。

**数据范围与要求**　有 1 到 10,000 个闭区间，端点为 0 到 10,000 的整数，起点可等于终点。两个区间共用一个端点就需要合并。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 60.85 个百分点，内存击败率低 31.17 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764027433/) | 172/172 | 8 ms | 39.52% | 23 MB | 15.73% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764032068/) | 172/172 | 3 ms | 90.40% | 22.1 MB | 76.34% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764169881/) | 172/172 | 8 ms | 34.13% | 23.4 MB | 60.37% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764187187/) | 172/172 | 1 ms | 94.99% | 23.5 MB | 29.20% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764169921/) | 172/172 | 8 ms | 73.99% | 48.6 MB | 13.41% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764232518/) | 172/172 | 1 ms | 100.00% | 48.2 MB | 74.48% |

</div>

## 按左端排序后只与最后一段比较

先按起点排序。下一段起点大于最后一段终点时新开一段，否则将终点更新为两者较大者。

### 手推一例

输入为 `intervals = [[5,8],[1,3],[3,6],[10,10]]`。

输出 `[[1,8],[10,10]]`。

按左端排序后，前两个闭区间在 3 处相接，先合成 [1,6]。第三段从 5 开始，继续扩到 8。点区间 [10,10] 与它没有交集。

### 为什么成立

后续起点单调不减。某个区间一旦与当前段分离，它之前的所有已完成区间都不可能再与新输入相交，因此只需检查最后一段。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

闭区间 [1,4] 和 [4,7] 共享端点，应合为一段。排序会改变输入次序，Python 排序还会使用临时空间。

### 如何选解法

按起点排序适用于坐标跨度很大的区间。若端点都落在很小的非负整数范围内，可以按起点直接存最大终点。设坐标范围大小为 U，这样需要 O(n+U) 时间和 O(U) 存储。只有几个区间而端点相隔很远时，排序更合适。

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

### C++ · 基础解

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

## C++ · 按左端点记录最远右端点

利用题目端点为 0 到 10000 的整数这一条件。相同左端点只保留最长区间，按坐标递增扫描时，左端点不超过当前右界的区间一定可以并入。若最大端点为 U，时间 O(n+U)，辅助空间 O(U)。端点稀疏且范围很大时，排序版本更合适。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        int high = 0;
        for (const auto& row : intervals)
            high = max(high, row[0]);
        vector<int> end(high + 1, -1);
        for (const auto& row : intervals)
            end[row[0]] = max(end[row[0]], row[1]);
        vector<vector<int>> result;
        for (int x = 0; x <= high; ++x) {
            if (end[x] < 0) continue;
            if (result.empty() || x > result.back()[1])
                result.push_back({x, end[x]});
            else
                result.back()[1] = max(result.back()[1], end[x]);
        }
        return result;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 以起点为下标保留最大的终点

在题设坐标范围内建立索引表。相同起点只保留最大的右端点，再按起点从小到大扫描，若新起点恰好等于上一个区间的右端点也要合并。以 U 表示最大的起点，时间 O(n+U)，辅助空间 O(U)，适合端点范围较小的题设。

### Java · 对照解

```java
class Solution {
    public int[][] merge(int[][] intervals) {
        int upper = 0;
        for (int[] r : intervals)
            upper = Math.max(upper, r[0]);
        int[] far = new int[upper + 1];
        Arrays.fill(far, -1);
        for (int[] r : intervals)
            far[r[0]] = Math.max(far[r[0]], r[1]);
        List<int[]> out = new ArrayList<>();
        int[] last = null;
        for (int i = 0; i <= upper; i++) {
            if (far[i] < 0) continue;
            if (last == null || last[1] < i) {
                last = new int[] {i, far[i]};
                out.add(last);
            } else
                last[1] = Math.max(last[1], far[i]);
        }
        return out.toArray(new int[out.size()][]);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,615 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 56` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
