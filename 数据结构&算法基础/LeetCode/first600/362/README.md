# 362. 敲击计数器

中等 · 算法 · [原题](https://leetcode.cn/problems/design-hit-counter/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../361/README.md) · [下一题](../363/README.md)

按时间先后登记点击，随时返回过去三百秒内的点击次数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0362.Design%20Hit%20Counter/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按秒压缩记录并淘汰窗口外的时间桶

把同一秒的多次点击合成一个计数，按时间先后加入双端队列。每次操作先移除不在窗口内的桶，同步维护总数。

### 为什么成立

队列按时间有序，过期桶必然连续位于队首。每个桶只入队出队一次，保留的各桶之和即为当前窗口点击数。

时间复杂度为 `每次均摊 O(1)`，辅助空间为 `O(300)`。

### 边界条件

恰好早三百秒的点击不计入，当前秒的全部点击都有效。

### Python 3

```python
from collections import deque


class HitCounter:
    def __init__(self):
        self.q = deque()
        self.total = 0

    def _expire(self, t):
        while self.q and self.q[0][0] <= t - 300:
            self.total -= self.q.popleft()[1]

    def hit(self, timestamp):
        self._expire(timestamp)
        if self.q and self.q[-1][0] == timestamp:
            self.q[-1][1] += 1
        else:
            self.q.append([timestamp, 1])
        self.total += 1

    def getHits(self, timestamp):
        self._expire(timestamp)
        return self.total
```

## C++ 与 Java 的实现细节

把时间按 300 取模放入环形槽。命中相同时间就累加，跨过整轮就清除旧记录。查询时只纳入最近 300 秒且严格小于 300 秒时间差的槽位。写入 O(1)，查询和空间 O(300)。

### C++

```cpp
class HitCounter {
    int stamp[300] = {}, freq[300] = {};

public:
    void hit(int timestamp) {
        int i = timestamp % 300;
        if (stamp[i] != timestamp) {
            stamp[i] = timestamp;
            freq[i] = 0;
        }
        freq[i]++;
    }
    int getHits(int timestamp) {
        int ans = 0;
        for (int i = 0; i < 300; i++)
            if (timestamp - stamp[i] < 300) ans += freq[i];
        return ans;
    }
};
```

### Java

```java
class HitCounter {
    private final int[] stamp = new int[300], freq = new int[300];
    public void hit(int timestamp) {
        int i = timestamp % 300;
        if (stamp[i] != timestamp) {
            stamp[i] = timestamp;
            freq[i] = 0;
        }
        freq[i]++;
    }
    public int getHits(int timestamp) {
        int ans = 0;
        for (int i = 0; i < 300; i++)
            if (timestamp - stamp[i] < 300) ans += freq[i];
        return ans;
    }
}
```

## 本地复核

Python 3 通过 500 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
