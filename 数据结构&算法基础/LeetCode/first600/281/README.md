# 281. 锯齿迭代器

中等 · 算法 · [原题](https://leetcode.cn/problems/zigzag-iterator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../280/README.md) · [下一题](../282/README.md)

交替读取两个向量，较短者耗尽后继续读完另一向量。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0281.Zigzag%20Iterator/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 将还有元素的游标轮流放回队尾

队列中每个未读完的向量仅保留一个当前位置。取出队首并返回对应元素，有后续时把新游标放到队尾。

### 为什么成立

每轮按队列中的相对次序依次访问仍有元素的向量，已耗尽的向量不会再次入队。

时间复杂度为 `每次 O(1)`，辅助空间为 `O(1)，两个输入只保存游标`。

### 边界条件

初始化跳过空向量。相同思路可推广到任意多个向量。

### Python 3

```python
from collections import deque


class ZigzagIterator:
    def __init__(self, v1, v2):
        self.q = deque((v, 0) for v in (v1, v2) if v)

    def next(self):
        v, i = self.q.popleft()
        if i + 1 < len(v):
            self.q.append((v, i + 1))
        return v[i]

    def hasNext(self):
        return bool(self.q)
```

## C++ 与 Java 的实现细节

队列只保存还没耗尽的迭代器。每次取队首的一个值，有剩余才放回队尾，使长短不同的两组也能交替读取。对两组顺序迭代器，单次 O(1)，额外空间 O(1)，输入序列应保持有效。

### C++

```cpp
class ZigzagIterator {
    using It = vector<int>::const_iterator;
    queue<pair<It, It>> q;

public:
    ZigzagIterator(vector<int>& v1, vector<int>& v2) {
        if (!v1.empty()) q.emplace(v1.begin(), v1.end());
        if (!v2.empty()) q.emplace(v2.begin(), v2.end());
    }
    int next() {
        auto p = q.front();
        q.pop();
        int x = *p.first++;
        if (p.first != p.second) q.push(p);
        return x;
    }
    bool hasNext() {
        return !q.empty();
    }
};
```

### Java

```java
public class ZigzagIterator {
    private final Queue<Iterator<Integer>> q = new ArrayDeque<>();
    public ZigzagIterator(List<Integer> v1, List<Integer> v2) {
        if (!v1.isEmpty()) q.add(v1.iterator());
        if (!v2.isEmpty()) q.add(v2.iterator());
    }
    public int next() {
        var it = q.remove();
        int x = it.next();
        if (it.hasNext()) q.add(it);
        return x;
    }
    public boolean hasNext() {
        return !q.isEmpty();
    }
}
```

## 本地复核

Python 3 通过 216 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
