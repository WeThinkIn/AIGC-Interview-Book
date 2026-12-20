# 354. 俄罗斯套娃信封问题

困难 · 算法 · [原题](https://leetcode.cn/problems/russian-doll-envelopes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../353/README.md) · [下一题](../355/README.md)

信封宽和高都严格更大时才能套在外面，求最长嵌套链。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/russian-doll-envelopes/submissions/764045690/) | 87/87 | 122 ms | 87.37% | 54 MB | 33.43% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 同宽逆序后求高度的严格递增子序列

按宽度升序、相同宽度的高度降序排列。再维护每种链长的最小末尾高度，用二分定位高度应替换的位置。

### 为什么成立

宽度递增的合法链会成为高度递增的子序列。同宽组的高度非递增，所以严格递增子序列至多取其中一个，反向也能构成合法链。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

对高度相等的情况用左侧插入点替换，以免把相等元素误算作增长。排序会修改输入顺序。

### Python 3

```python
from bisect import bisect_left


class Solution:
    def maxEnvelopes(self, envelopes):
        envelopes.sort(key=lambda p: (p[0], -p[1]))
        tails = []
        for w, h in envelopes:
            i = bisect_left(tails, h)
            if i == len(tails):
                tails.append(h)
            else:
                tails[i] = h
        return len(tails)
```

## C++ 与 Java 的实现细节

宽度升序、同宽高度降序，保证两只同宽信封无法同时进入严格递增子序列。二分更新每种长度可达到的最小结尾高度。时间 O(n log n)，空间 O(n)，会重排输入。

### C++

```cpp
class Solution {
public:
    int maxEnvelopes(vector<vector<int>>& envelopes) {
        sort(envelopes.begin(), envelopes.end(),
             [](const auto& a, const auto& b) { return a[0] != b[0] ? a[0] < b[0] : a[1] > b[1]; });
        vector<int> tail;
        for (auto& e : envelopes) {
            auto p = lower_bound(tail.begin(), tail.end(), e[1]);
            if (p == tail.end())
                tail.push_back(e[1]);
            else
                *p = e[1];
        }
        return tail.size();
    }
};
```

### Java

```java
class Solution {
    public int maxEnvelopes(int[][] envelopes) {
        Arrays.sort(envelopes,
            (a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : Integer.compare(b[1], a[1]));
        int[] tail = new int[envelopes.length];
        int size = 0;
        for (int[] e : envelopes) {
            int p = Arrays.binarySearch(tail, 0, size, e[1]);
            if (p < 0) p = -p - 1;
            tail[p] = e[1];
            if (p == size) size++;
        }
        return size;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
