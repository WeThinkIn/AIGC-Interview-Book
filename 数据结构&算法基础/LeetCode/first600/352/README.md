# 352. 将数据流变为多个不相交区间

困难 · 算法 · [原题](https://leetcode.cn/problems/data-stream-as-disjoint-intervals/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../351/README.md) · [下一题](../353/README.md)

在整数流中不断添加新数字，并随时返回由已有数字组成的所有最大连续区间。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/data-stream-as-disjoint-intervals/submissions/764045622/) | 9/9 | 0 ms | 100.00% | 19.2 MB | 81.54% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只合并新数字左右相邻的连续分量

每个不同数字对应一个并查集节点。新值只与相差一的已有数字合并，根节点维护当前区间的左右边界。输出时对所有根的区间按左端点排序。

### 为什么成立

整数连续区间与相邻整数连边后的连通分量完全一致。插入只会新建一个点或连接它左右的分量。按区间大小合并并配合路径压缩实现高效更新。k 为区间数。

时间复杂度为 `加入摊还 O(α(n))，查询 O(k log(k+1))`，辅助空间为 `O(n)`。

### 边界条件

重复插入应直接忽略。返回区间副本，避免调用者改动内部记录。

### Python 3

```python
class SummaryRanges:
    def __init__(self):
        self.parent = {}
        self.ends = {}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def addNum(self, value):
        if value in self.parent:
            return
        self.parent[value] = value
        self.ends[value] = [value, value]
        for x in (value - 1, value + 1):
            if x not in self.parent:
                continue
            a, b = self.find(value), self.find(x)
            if a == b:
                continue
            if self.ends[a][1] - self.ends[a][0] < self.ends[b][1] - self.ends[b][0]:
                a, b = b, a
            self.parent[b] = a
            lo, hi = self.ends.pop(b)
            self.ends[a] = [min(lo, self.ends[a][0]), max(hi, self.ends[a][1])]

    def getIntervals(self):
        return [row.copy() for row in sorted(self.ends.values())]
```

## C++ 与 Java 的实现细节

按区间左端排序，插入时只需要检查左右两个邻居。已覆盖就跳过，同时相邻则合并两段。若现有区间数为 K，插入 O(log K)，输出 O(K)，空间 O(K)。

### C++

```cpp
class SummaryRanges {
    map<int, int> ranges;

public:
    void addNum(int x) {
        auto hi = ranges.upper_bound(x);
        int l = x, r = x;
        if (hi != ranges.begin()) {
            auto lo = prev(hi);
            if (lo->second >= x) return;
            if (lo->second == x - 1) l = lo->first;
        }
        if (hi != ranges.end() && hi->first == x + 1) {
            r = hi->second;
            ranges.erase(hi);
        }
        ranges[l] = r;
    }
    vector<vector<int>> getIntervals() {
        vector<vector<int>> out;
        for (auto [a, b] : ranges)
            out.push_back({a, b});
        return out;
    }
};
```

### Java

```java
class SummaryRanges {
    private final TreeMap<Integer, Integer> ranges = new TreeMap<>();
    public void addNum(int x) {
        var lo = ranges.floorEntry(x);
        if (lo != null && lo.getValue() >= x) return;
        var hi = ranges.higherEntry(x);
        int l = x, r = x;
        if (lo != null && lo.getValue() == x - 1) l = lo.getKey();
        if (hi != null && hi.getKey() == x + 1) {
            r = hi.getValue();
            ranges.remove(hi.getKey());
        }
        ranges.put(l, r);
    }
    public int[][] getIntervals() {
        int[][] out = new int[ranges.size()][2];
        int i = 0;
        for (var p : ranges.entrySet()) {
            out[i][0] = p.getKey();
            out[i++][1] = p.getValue();
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 1 + 64 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
