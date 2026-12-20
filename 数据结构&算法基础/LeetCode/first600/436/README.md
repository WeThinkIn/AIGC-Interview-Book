# 436. 寻找右区间

中等 · 算法 · [原题](https://leetcode.cn/problems/find-right-interval/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../435/README.md) · [下一题](../437/README.md)

为每个区间找到起点不小于它的终点且起点最小的区间，返回原下标。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-right-interval/submissions/764049407/) | 21/21 | 17 ms | 94.22% | 24.2 MB | 37.34% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二分定位不小于右端点的首个起点

记录每个起点对应的原位置，排序所有起点。按原区间顺序对各自右端点执行下界查询。

### 为什么成立

有序起点中左侧插入位置之前的值都小于目标，该位置若存在就给出了最小的可行起点。题设起点唯一，映射可确定原下标。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

找不到时返回 −1。零长度区间可以选择自身。

### Python 3

```python
from bisect import bisect_left


class Solution:
    def findRightInterval(self, intervals):
        ids = {a: i for i, (a, b) in enumerate(intervals)}
        starts = sorted(ids)
        ans = []
        for a, b in intervals:
            i = bisect_left(starts, b)
            ans.append(ids[starts[i]] if i < len(starts) else -1)
        return ans
```

## C++ 与 Java 的实现细节

将起点与原下标成对排序，对每个终点查找首个不小于它的起点。闭端点允许相等，找不到就返回负一。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> findRightInterval(vector<vector<int>>& intervals) {
        vector<pair<int, int>> starts;
        int n = intervals.size();
        for (int i = 0; i < n; i++)
            starts.emplace_back(intervals[i][0], i);
        sort(starts.begin(), starts.end());
        vector<int> out(n, -1);
        for (int i = 0; i < n; i++) {
            auto p = lower_bound(starts.begin(), starts.end(), make_pair(intervals[i][1], -1));
            if (p != starts.end()) out[i] = p->second;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] findRightInterval(int[][] intervals) {
        int n = intervals.length;
        long[] starts = new long[n];
        for (int i = 0; i < n; i++)
            starts[i] = ((long) intervals[i][0] << 32) | i;
        Arrays.sort(starts);
        int[] ans = new int[n];
        for (int i = 0; i < n; i++) {
            int p = Arrays.binarySearch(starts, (long) intervals[i][1] << 32);
            if (p < 0) p = ~p;
            ans[i] = p < n ? (int) starts[p] : -1;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
