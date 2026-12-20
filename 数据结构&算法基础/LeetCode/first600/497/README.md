# 497. 非重叠矩形中的随机点

中等 · 算法 · [原题](https://leetcode.cn/problems/random-point-in-non-overlapping-rectangles/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../496/README.md) · [下一题](../498/README.md)

从多个互不相交的轴对齐矩形里，等概率选取一个包含边界在内的整数格点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/random-point-in-non-overlapping-rectangles/submissions/764052453/) | 35/35 | 20 ms | 89.09% | 22.5 MB | 81.82% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 将不相交矩形中的整数点连续编号

按矩形计算格点数的前缀和，均匀抽取一个从零开始的总编号。二分定位矩形后，减去之前矩形的点数，再按本矩形的宽度做整除和取余。

### 为什么成立

不相交条件使每个整数点都拥有唯一编号。总编号均匀，解码后所有格点也等概率，矩形大小的影响已包含在编号区间的长度中。

时间复杂度为 `构造 O(n)，抽样 O(log n)`，辅助空间为 `O(n)`。

### 边界条件

两端坐标都算在内，宽和高都要加一。前缀和是右侧开区间端点，编号等于端点时应归入下一段。

### Python 3

```python
from bisect import bisect_right
from random import randrange


class Solution:
    def __init__(self, rects):
        self.rects = rects
        self.ends = []
        total = 0
        for x, y, u, v in rects:
            total += (u - x + 1) * (v - y + 1)
            self.ends.append(total)

    def pick(self):
        ticket = randrange(self.ends[-1])
        i = bisect_right(self.ends, ticket)
        if i:
            ticket -= self.ends[i - 1]
        x, y, u, v = self.rects[i]
        row, col = divmod(ticket, u - x + 1)
        return [x + col, y + row]
```

## C++ 与 Java 的实现细节

矩形包括边界，宽高都要加一。各矩形按格点数占用一段连续编号，随机抽取全局编号后二分定位矩形，商和余数给出纵横坐标。构造与空间 O(n)，单次抽样 O(log n)。

### C++

```cpp
class Solution {
    vector<vector<int>> rects;
    vector<long long> prefix;
    mt19937_64 rng{random_device{}()};

public:
    Solution(vector<vector<int>>& input) : rects(input) {
        long long s = 0;
        for (auto& r : rects) {
            s += 1LL * (r[2] - r[0] + 1) * (r[3] - r[1] + 1);
            prefix.push_back(s);
        }
    }
    vector<int> pick() {
        long long k = uniform_int_distribution<long long>(0, prefix.back() - 1)(rng);
        int i = upper_bound(prefix.begin(), prefix.end(), k) - prefix.begin();
        if (i) k -= prefix[i - 1];
        auto& r = rects[i];
        int w = r[2] - r[0] + 1;
        return {r[0] + (int)(k % w), r[1] + (int)(k / w)};
    }
};
```

### Java

```java
class Solution {
    private final int[][] rects;
    private final long[] prefix;
    public Solution(int[][] rects) {
        this.rects = rects;
        prefix = new long[rects.length];
        long s = 0;
        for (int i = 0; i < rects.length; i++) {
            var r = rects[i];
            s += (long) (r[2] - r[0] + 1) * (r[3] - r[1] + 1);
            prefix[i] = s;
        }
    }
    public int[] pick() {
        long k =
            java.util.concurrent.ThreadLocalRandom.current().nextLong(prefix[prefix.length - 1]);
        int i = Arrays.binarySearch(prefix, k + 1);
        if (i < 0) i = ~i;
        if (i > 0) k -= prefix[i - 1];
        int[] r = rects[i];
        int w = r[2] - r[0] + 1;
        return new int[] {r[0] + (int) (k % w), r[1] + (int) (k / w)};
    }
}
```

## 本地复核

Python 3 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
