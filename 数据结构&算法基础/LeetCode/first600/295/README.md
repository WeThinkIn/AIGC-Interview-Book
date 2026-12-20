# 295. 数据流的中位数

困难 · 算法 · [原题](https://leetcode.cn/problems/find-median-from-data-stream/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../294/README.md) · [下一题](../296/README.md)

数据流不断加入整数，随时返回当前中位数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764030133/) | 22/22 | 128 ms | 93.43% | 42.2 MB | 15.96% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用两个堆维护有序分割

用负数最小堆表示较小一半的最大堆，用正常最小堆表示较大一半。两侧等长时将大堆与新数中的最小值转入小半边，反之将小半边与新数中的最大值转入大半边。

### 为什么成立

每步后较小一半的最大值不超过较大一半的最小值，两堆大小相等或较小一半多一项。奇数个元素时取前者堆顶，偶数时取两边堆顶平均值。

时间复杂度为 `插入 O(log n)，查询 O(1)`，辅助空间为 `O(n)`。

### 边界条件

小半边保存的是相反数，读取堆顶时要还原符号。先插入再弹出与直接替换堆顶的语义不同，空堆时尤其明显。

### Python 3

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

## C++ 与 Java 的实现细节

最大堆保存较小的一半，最小堆保存较大的一半。让前者数量等于后者或比后者多一，堆顶就决定中位数。插入 O(log n)，查询 O(1)，空间 O(n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 1 + 45 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
