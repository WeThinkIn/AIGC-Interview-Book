# 284. 窥视迭代器

中等 · 算法 · [原题](https://leetcode.cn/problems/peeking-iterator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../283/README.md) · [下一题](../285/README.md)

为只提供 next 和 hasNext 的迭代器补充 peek 操作，可以预览下个元素而不消耗它。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/peeking-iterator/submissions/764040390/) | 15/15 | 48 ms | 72.15% | 19.4 MB | 60.76% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用一个缓存槽保留提前读取的元素

第一次预览时从底层读取并标记缓存有效。后续预览复用缓存。真正读取时若缓存有效就先消费缓存，否则直接读取底层。

### 为什么成立

对外可见的剩余序列始终由缓存里的元素和底层剩余序列拼接而成。预览只是在两部分之间移动分界，序列保持不变。

时间复杂度为 `每次 O(1)`，辅助空间为 `O(1)`。

### 边界条件

即使底层迭代器已经耗尽，只要缓存有效，hasNext 就必须返回真。

### Python 3

```python
class PeekingIterator:
    def __init__(self, iterator):
        self.data = iterator
        self.ready = False
        self.preview = None

    def peek(self):
        if not self.ready:
            self.preview = self.data.next()
            self.ready = True
        return self.preview

    def next(self):
        if self.ready:
            self.ready = False
            return self.preview
        return self.data.next()

    def hasNext(self):
        return self.ready or self.data.hasNext()
```

## C++ 与 Java 的实现细节

只缓冲下一个整数。peek 在缓存为空时才读取，next 优先消费缓存，hasNext 同时检查缓存与底层迭代器。每个操作 O(1) 时间，额外空间 O(1)。

### C++

```cpp
class PeekingIterator : public Iterator {
    optional<int> pending;

public:
    PeekingIterator(const vector<int>& nums) : Iterator(nums) {}
    int peek() {
        if (!pending) pending = Iterator::next();
        return *pending;
    }
    int next() {
        if (!pending) return Iterator::next();
        int x = *pending;
        pending.reset();
        return x;
    }
    bool hasNext() const {
        return pending.has_value() || Iterator::hasNext();
    }
};
```

### Java

```java
class PeekingIterator implements Iterator<Integer> {
    private final Iterator<Integer> it;
    private Integer pending;
    public PeekingIterator(Iterator<Integer> iterator) {
        it = iterator;
    }
    public Integer peek() {
        if (pending == null) pending = it.next();
        return pending;
    }
    public Integer next() {
        if (pending == null) return it.next();
        Integer x = pending;
        pending = null;
        return x;
    }
    public boolean hasNext() {
        return pending != null || it.hasNext();
    }
}
```

## 本地复核

Python 3 通过 1 + 64 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
