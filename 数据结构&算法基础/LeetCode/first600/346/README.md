# 346. 数据流中的移动平均值

简单 · 算法 · [原题](https://leetcode.cn/problems/moving-average-from-data-stream/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../345/README.md) · [下一题](../347/README.md)

每次加入一个数，返回最近至多 k 个数的平均值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0346.Moving%20Average%20from%20Data%20Stream/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 固定窗口队列维护滚动总和

入队时增加总和，队列过长时移除最早一个值并从总和中扣除，最后除以队列的实际长度。

### 为什么成立

每次操作后队列恰好保留要求范围内的后缀，而总和与队列的增减同步，所以相除得到当前平均值。

时间复杂度为 `每次 O(1)`，辅助空间为 `O(k)，k 为窗口长度`。

### 边界条件

前几次数量尚未达到窗口大小时，分母要使用实际收到的数量。

### Python 3

```python
from collections import deque


class MovingAverage:
    def __init__(self, size):
        self.q = deque()
        self.limit = size
        self.total = 0

    def next(self, val):
        self.q.append(val)
        self.total += val
        if len(self.q) > self.limit:
            self.total -= self.q.popleft()
        return self.total / len(self.q)
```

## C++ 与 Java 的实现细节

环形数组的写入位置同时指向下一次要移出的值。更新总和后按已有元素个数求均值，未装满时分母小于窗口长度。每次操作 O(1)，空间 O(k)。

### C++

```cpp
class MovingAverage {
    vector<int> data;
    int pos = 0, count = 0;
    long long sum = 0;

public:
    MovingAverage(int size) : data(size) {}
    double next(int val) {
        sum += (long long)val - data[pos];
        data[pos] = val;
        pos = (pos + 1) % data.size();
        if (count < data.size()) count++;
        return (double)sum / count;
    }
};
```

### Java

```java
class MovingAverage {
    private final int[] data;
    private int pos, count;
    private long sum;
    public MovingAverage(int size) {
        data = new int[size];
    }
    public double next(int val) {
        sum += (long) val - data[pos];
        data[pos] = val;
        pos = (pos + 1) % data.length;
        if (count < data.length) count++;
        return (double) sum / count;
    }
}
```

## 本地复核

Python 3 通过 900 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
