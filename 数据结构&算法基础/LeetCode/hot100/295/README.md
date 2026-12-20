# 295. 数据流的中位数

Hot 100 · 第 76 题 · 堆

困难 · 算法 · [原题](https://leetcode.cn/problems/find-median-from-data-stream/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../347/README.md) · [下一题](../121/README.md)

数据流不断加入整数，随时返回当前中位数。

**数据范围与要求**　插入的数在 −100,000 到 100,000 之间。插入与查询合计最多 50,000 次，查询前至少有一个数。元素个数为偶数时取中间两项的平均值。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 4.89 个百分点，内存击败率低 94.07 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[第三解](Extended.java)。与内存击败率最高的版本相比，时间击败率高 0.25 个百分点，内存击败率低 94.32 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764030133/) | 22/22 | 128 ms | 93.43% | 42.2 MB | 15.96% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764236149/) | 22/22 | 464 ms | 5.90% | 42.6 MB | 8.38% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764185328/) | 22/22 | 79 ms | 75.92% | 145 MB | 99.09% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764236170/) | 22/22 | 113 ms | 22.56% | 159.2 MB | 5.01% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764237776/) | 22/22 | 76 ms | 80.80% | 161.8 MB | 5.01% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764185386/) | 22/22 | 133 ms | 64.01% | 109.1 MB | 89.02% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764236200/) | 22/22 | 103 ms | 99.57% | 106.7 MB | 99.79% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764237796/) | 22/22 | 90 ms | 99.83% | 111.4 MB | 5.47% |

</div>

## 用两个堆维护有序分割

用负数最小堆表示较小一半的最大堆，用正常最小堆表示较大一半。两侧等长时将大堆与新数中的最小值转入小半边，反之将小半边与新数中的最大值转入大半边。

### 手推一例

输入为 `操作 = ["MedianFinder","addNum","addNum","findMedian","addNum","findMedian"]`，`参数 = [[],[7],[2],[],[4],[]]`。

逐步返回值（含构造操作） `[null,null,null,4.5,null,4.0]`。

插入 7 和 2 后，两半各有一个数，中位数为 4.5。再插入 4，排序后它位于正中间。下半部分多保存一项时，堆顶就是 4。

### 为什么成立

每步后较小一半的最大值不超过较大一半的最小值，两堆大小相等或较小一半多一项。奇数个元素时取前者堆顶，偶数时取两边堆顶平均值。

时间复杂度为 `插入 O(log n)，查询 O(1)`，辅助空间为 `O(n)`。

### 边界条件

小半边保存的是相反数，读取堆顶时要还原符号。先插入再弹出与直接替换堆顶的语义不同，空堆时尤其明显。

### 如何选解法

持续插入且每次都要查中位数时，双堆能把查询降到 O(1)，插入为 O(log n)。若数值范围紧凑，可以用树状数组统计频数，按秩找到中间位置。偶数个元素要取两个中间值的平均数，固定宽度整数先转宽再相加更稳妥。

### Python 3 · 基础解

```python
from heapq import heappush, heappushpop


class MedianFinder:
    def __init__(self):
        self.small = []
        self.large = []

    def addNum(self, num: int) -> None:
        if len(self.small) == len(self.large):
            heappush(self.small, -heappushpop(self.large, num))
        else:
            heappush(self.large, -heappushpop(self.small, -num))

    def findMedian(self) -> float:
        if len(self.small) > len(self.large):
            return float(-self.small[0])
        return (self.large[0] - self.small[0]) / 2
```

## Python 3 · 用树状数组按秩查询中间两个数

题设取值为 −100000 到 100000。按值平移后，用树状数组记录频次。借助二进制试探找到前缀频次首次达到目标秩的值，奇数个数时只查一次，偶数个数时取中间两项的平均。设值域大小为 U，初始化时间和空间 O(U)，每次插入和查询均为 O(log U)。

### Python 3 · 对照解

```python
class MedianFinder:
    def __init__(self):
        self.freq = [0] * 200002
        self.size = 0

    def addNum(self, num):
        self.size += 1
        i = num + 100001
        while i < len(self.freq):
            self.freq[i] += 1
            i += i & -i

    def _kth(self, k):
        pos = 0
        step = 1 << (len(self.freq).bit_length() - 1)
        while step:
            q = pos + step
            if q < len(self.freq) and self.freq[q] < k:
                k -= self.freq[q]
                pos = q
            step >>= 1
        return pos - 100000

    def findMedian(self):
        mid = (self.size + 1) // 2
        x = self._kth(mid)
        return float(x) if self.size % 2 else (x + self._kth(mid + 1)) / 2
```

## C++ 与 Java 的实现细节

最大堆保存较小的一半，最小堆保存较大的一半。让前者数量等于后者或比后者多一，堆顶就决定中位数。插入 O(log n)，查询 O(1)，空间 O(n)。

### C++ · 基础解

```cpp
class MedianFinder {
    priority_queue<int> small;
    priority_queue<int, vector<int>, greater<int>> large;

public:
    MedianFinder() = default;
    void addNum(int num) {
        if (small.empty() || num <= small.top())
            small.push(num);
        else
            large.push(num);
        if (small.size() > large.size() + 1) {
            large.push(small.top());
            small.pop();
        } else if (large.size() > small.size()) {
            small.push(large.top());
            large.pop();
        }
    }
    double findMedian() {
        return small.size() == large.size() ? (double(small.top()) + large.top()) / 2
                                            : small.top();
    }
};
```

## C++ · 维护指向较小中位数的有序集合迭代器

有序多重集合按非降序保存所有值。重复值插在同值组末尾。用迭代器指向偏左的中位数。插入前长度为偶数时，若新值不小于它，迭代器右移。插入前长度为奇数时，若新值小于它，迭代器左移。偶数个数的中位数等于当前元素与后继的平均值。插入时间 O(log n)，查询时间 O(1)，总空间 O(n)。

### C++ · 对照解

```cpp
class MedianFinder {
    multiset<int> values;
    multiset<int>::iterator middle;

public:
    MedianFinder() = default;
    void addNum(int num) {
        auto n = values.size();
        values.insert(num);
        if (!n) {
            middle = values.begin();
            return;
        }
        if (n % 2 == 0) {
            if (num >= *middle) ++middle;
        } else if (num < *middle)
            --middle;
    }
    double findMedian() {
        if (values.size() % 2) return *middle;
        return (double(*middle) + *next(middle)) / 2;
    }
};
```

## C++ · 按值域维护可查询排名的树状数组

题面限制输入在 −100000 到 100000 之间。用树状数组记录各值的累计频数，插入时沿父区间递增。查询第 k 小时从最大二进制位向下试探，只跳过总数小于剩余 k 的完整区间。结束时第一个未跳过的位置就是目标。奇数项查询一次，偶数项取中间两次结果的平均值。值域大小为 U，初始化时间与空间 O(U)，插入和查询均为 O(log U)。若要频繁查询而数值跨度不受限制，双堆能用 O(1) 时间读出中位数。

### C++ · 第三解

```cpp
class MedianFinder {
    static constexpr int U = 200001;
    vector<int> sums;
    int size = 0;
    int kth(int k) const {
        int at = 0;
        for (int step = 1 << 17; step; step >>= 1) {
            int next = at + step;
            if (next <= U && sums[next] < k) {
                at = next;
                k -= sums[next];
            }
        }
        return at - 100000;
    }

public:
    MedianFinder() : sums(U + 1) {}
    void addNum(int num) {
        ++size;
        for (int i = num + 100001; i <= U; i += i & -i)
            ++sums[i];
    }
    double findMedian() {
        int a = kth((size + 1) / 2);
        if (size % 2) return a;
        return (a + kth(size / 2 + 1)) * 0.5;
    }
};
```

## Java 实现

### Java · 基础解

```java
class MedianFinder {
    private final PriorityQueue<Integer> small = new PriorityQueue<>(Comparator.reverseOrder()),
                                         large = new PriorityQueue<>();
    public MedianFinder() {}
    public void addNum(int num) {
        if (small.isEmpty() || num <= small.peek())
            small.offer(num);
        else
            large.offer(num);
        if (small.size() > large.size() + 1)
            large.offer(small.poll());
        else if (large.size() > small.size())
            small.offer(large.poll());
    }
    public double findMedian() {
        return small.size() == large.size() ? ((double) small.peek() + large.peek()) / 2
                                            : small.peek();
    }
}
```

## Java · 用原始整型堆保留上下两半

让较小的一半使用大根堆，较大的一半使用小根堆，堆元素直接存放在可扩展的 int 数组中。插入后通过两堆间移动一次堆顶恢复大小差约束。无需给每个数字创建包装对象。每次插入均摊 O(log n)，读取 O(1)，空间 O(n)。

### Java · 对照解

```java
class MedianFinder {
    private static final class Heap {
        int[] a = new int[16];
        int n = 0;
        final boolean lower;
        Heap(boolean lower) {
            this.lower = lower;
        }
        boolean higher(int x, int y) {
            return lower ? x > y : x < y;
        }
        void add(int x) {
            if (n == a.length) a = Arrays.copyOf(a, n * 2);
            int i = n++;
            while (i > 0) {
                int parent = (i - 1) / 2;
                if (!higher(x, a[parent])) break;
                a[i] = a[parent];
                i = parent;
            }
            a[i] = x;
        }
        int pop() {
            int y = a[0], x = a[--n], i = 0;
            while (2 * i + 1 < n) {
                int child = 2 * i + 1;
                if (child + 1 < n && higher(a[child + 1], a[child])) child++;
                if (!higher(a[child], x)) break;
                a[i] = a[child];
                i = child;
            }
            a[i] = x;
            return y;
        }
    }
    private final Heap left = new Heap(true), right = new Heap(false);
    public MedianFinder() {}
    public void addNum(int num) {
        if (left.n == 0 || num <= left.a[0])
            left.add(num);
        else
            right.add(num);
        if (left.n > right.n + 1)
            right.add(left.pop());
        else if (right.n > left.n)
            left.add(right.pop());
    }
    public double findMedian() {
        return left.n > right.n ? left.a[0] : ((double) left.a[0] + right.a[0]) / 2;
    }
}
```

## Java · 按值域维护可查询排名的树状数组

题面限制输入在 −100000 到 100000 之间。用树状数组记录各值的累计频数，插入时沿父区间递增。查询第 k 小时从最大二进制位向下试探，只跳过总数小于剩余 k 的完整区间。结束时第一个未跳过的位置就是目标。奇数项查询一次，偶数项取中间两次结果的平均值。值域大小为 U，初始化时间与空间 O(U)，插入和查询均为 O(log U)。若要频繁查询而数值跨度不受限制，双堆能用 O(1) 时间读出中位数。

### Java · 第三解

```java
class MedianFinder {
    private static final int U = 200001;
    private final int[] sums = new int[U + 1];
    private int size;
    public MedianFinder() {}
    public void addNum(int num) {
        ++size;
        for (int i = num + 100001; i <= U; i += i & -i)
            ++sums[i];
    }
    private int kth(int k) {
        int at = 0;
        for (int step = Integer.highestOneBit(U); step != 0; step >>= 1) {
            int next = at + step;
            if (next <= U && sums[next] < k) {
                at = next;
                k -= sums[next];
            }
        }
        return at - 100000;
    }
    public double findMedian() {
        int a = kth((size + 1) / 2);
        if (size % 2 != 0) return a;
        return (a + kth(size / 2 + 1)) * 0.5;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 1 + 45 组、Python 3 · 对照解 通过 1 + 45 组、C++ · 基础解 通过 1 + 3 组、C++ · 对照解 通过 1 + 3 组、C++ · 第三解 通过 1 + 3 组、Java · 基础解 通过 1 + 3 组、Java · 对照解 通过 1 + 3 组、Java · 第三解 通过 1 + 3 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 50,000 次操作用于[专项测试](../check_design.py)。在 Hot 100 目录运行 `python3 -B check_design.py --only 295` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
