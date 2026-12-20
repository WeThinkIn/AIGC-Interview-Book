# 432. 全 O(1) 的数据结构

困难 · 算法 · [原题](https://leetcode.cn/problems/all-oone-data-structure/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../431/README.md) · [下一题](../433/README.md)

设计支持字符串计数增减、查询最大计数键和最小计数键的结构。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/all-oone-data-structure/submissions/764049198/) | 25/25 | 82 ms | 44.44% | 36 MB | 22.22% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/all-oone-data-structure/submissions/764160183/) | 25/25 | 71 ms | 72.17% | 36.7 MB | 16.50% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用相邻计数桶维护有序双向链表

按计数升序把非空桶连成双向链表，用哈希表记录每个键所在的桶。计数每次只变一，因此只需检查相邻桶，必要时在相邻位置新建。

### 为什么成立

若相邻桶的计数与目标不同，两者之间没有其他现存整数计数可阻挡插入。移走空桶后，哨兵的首尾邻居始终对应最小和最大计数。

时间复杂度为 `各操作期望 O(1)`，辅助空间为 `O(n)，n 为当前键数`。

### 边界条件

计数从一减到零时彻底移除键。桶内用有序字典直接读取首个键，空结构查询返回空串。

### Python 3 · 基础解

```python
from collections import OrderedDict


class Bucket:
    def __init__(self, count):
        self.count = count
        self.keys = OrderedDict()
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.root = Bucket(0)
        self.where = {}

    def _after(self, left, count):
        node = Bucket(count)
        node.prev, node.next = left, left.next
        left.next.prev = left.next = node
        return node

    def _move(self, key, old, new):
        if new is not None:
            self.where[key] = new
            new.keys[key] = None
        else:
            del self.where[key]
        if old is not self.root:
            del old.keys[key]
            if not old.keys:
                old.prev.next = old.next
                old.next.prev = old.prev

    def inc(self, key):
        cur = self.where.get(key, self.root)
        nxt = cur.next
        if nxt.count != cur.count + 1:
            nxt = self._after(cur, cur.count + 1)
        self._move(key, cur, nxt)

    def dec(self, key):
        cur = self.where[key]
        prev = cur.prev
        if cur.count == 1:
            prev = None
        elif prev.count != cur.count - 1:
            prev = self._after(prev, cur.count - 1)
        self._move(key, cur, prev)

    def getMaxKey(self):
        return next(iter(self.root.prev.keys), "")

    def getMinKey(self):
        return next(iter(self.root.next.keys), "")
```

## 频次桶内用紧凑数组和尾项回填

有序双向链表只保存非空频次桶，每个桶用列表存键。位置表同时记录桶及桶内下标，移出时把列表尾项放进空位。

增减一次只会移动到相邻频次，缺桶时直接插入。回填只改变一个键的下标，更新位置表后仍可直接定位。非空首尾桶始终对应最小与最大频次。

时间为 每次操作均摊期望 O(1)，辅助空间为 O(u)，u 为不同键数。减到零要删键，空桶也应立刻摘掉。并列时取桶尾即可。

### Python 3 · 对照解

```python
class Group:
    __slots__ = ("freq", "keys", "prev", "next")

    def __init__(self, freq):
        self.freq = freq
        self.keys = []
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.head = Group(0)
        self.pos = {}

    def _change(self, key, delta):
        old, i = self.pos.get(key, (self.head, 0))
        target = old.freq + delta
        if target:
            left = old if delta > 0 else old.prev
            dest = old.next if delta > 0 else left
            if dest.freq != target:
                dest = Group(target)
                dest.prev = left
                dest.next = left.next
                left.next.prev = dest
                left.next = dest
            self.pos[key] = (dest, len(dest.keys))
            dest.keys.append(key)
        else:
            del self.pos[key]
        if old is self.head:
            return
        last = old.keys.pop()
        if i < len(old.keys):
            old.keys[i] = last
            self.pos[last] = (old, i)
        if not old.keys:
            old.prev.next = old.next
            old.next.prev = old.prev

    def inc(self, key):
        self._change(key, 1)

    def dec(self, key):
        self._change(key, -1)

    def getMaxKey(self):
        return self.head.prev.keys[-1] if self.pos else ""

    def getMinKey(self):
        return self.head.next.keys[-1] if self.pos else ""
```

## C++ 与 Java 的实现细节

按出现次数递增维护双向桶链，每个桶保存当前次数相等的键。增减只需查看相邻桶，空桶立即移除，首尾桶直接给出极值。哈希操作期望为常数，空间 O(键数)。Java 使用保留插入顺序的集合，避免取首个键时遍历散列表的空槽。

### C++

```cpp
class AllOne {
    struct Bucket {
        int count;
        unordered_set<string> keys;
    };
    list<Bucket> buckets;
    using It = list<Bucket>::iterator;
    unordered_map<string, It> at;

public:
    void inc(string key) {
        auto it = at.find(key);
        auto cur = it == at.end() ? buckets.end() : it->second;
        int count = cur == buckets.end() ? 1 : cur->count + 1;
        auto dest = cur == buckets.end() ? buckets.begin() : next(cur);
        if (dest == buckets.end() || dest->count != count)
            dest = buckets.insert(dest, Bucket{count, {}});
        dest->keys.insert(key);
        at[key] = dest;
        if (cur != buckets.end()) {
            cur->keys.erase(key);
            if (cur->keys.empty()) buckets.erase(cur);
        }
    }
    void dec(string key) {
        auto cur = at.at(key);
        if (cur->count == 1)
            at.erase(key);
        else {
            int count = cur->count - 1;
            auto dest = cur != buckets.begin() && prev(cur)->count == count
                            ? prev(cur)
                            : buckets.insert(cur, Bucket{count, {}});
            dest->keys.insert(key);
            at[key] = dest;
        }
        cur->keys.erase(key);
        if (cur->keys.empty()) buckets.erase(cur);
    }
    string getMaxKey() {
        return buckets.empty() ? "" : *buckets.back().keys.begin();
    }
    string getMinKey() {
        return buckets.empty() ? "" : *buckets.front().keys.begin();
    }
};
```

### Java

```java
class AllOne {
    private static class Bucket {
        Bucket prev, next;
        int count;
        Set<String> keys = new LinkedHashSet<>();
        Bucket(int n) {
            count = n;
        }
    }
    private final Map<String, Bucket> at = new HashMap<>();
    private final Bucket head = new Bucket(0), tail = new Bucket(Integer.MAX_VALUE);
    public AllOne() {
        head.next = tail;
        tail.prev = head;
    }
    private Bucket after(Bucket p, int count) {
        if (p.next.count == count) return p.next;
        Bucket d = new Bucket(count);
        d.next = p.next;
        p.next.prev = d;
        d.prev = p;
        p.next = d;
        return d;
    }
    private void detach(Bucket p, String key) {
        p.keys.remove(key);
        if (p.keys.isEmpty()) {
            p.prev.next = p.next;
            p.next.prev = p.prev;
        }
    }
    public void inc(String key) {
        Bucket p = at.getOrDefault(key, head), q = after(p, p.count + 1);
        q.keys.add(key);
        at.put(key, q);
        if (p != head) detach(p, key);
    }
    public void dec(String key) {
        Bucket p = at.get(key);
        if (p.count == 1)
            at.remove(key);
        else {
            Bucket q = p.prev.count == p.count - 1 ? p.prev : after(p.prev, p.count - 1);
            q.keys.add(key);
            at.put(key, q);
        }
        detach(p, key);
    }
    public String getMaxKey() {
        return tail.prev == head ? "" : tail.prev.keys.iterator().next();
    }
    public String getMinKey() {
        return head.next == tail ? "" : head.next.keys.iterator().next();
    }
}
```

## 本地复核

基础解 通过 1 + 65 组、对照解 通过 1 + 65 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
