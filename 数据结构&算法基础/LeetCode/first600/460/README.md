# 460. LFU 缓存

困难 · 算法 · [原题](https://leetcode.cn/problems/lfu-cache/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../459/README.md) · [下一题](../461/README.md)

实现固定容量缓存，优先淘汰访问频次最低者，频次相同则淘汰最久未使用者。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/lfu-cache/submissions/764050651/) | 26/26 | 176 ms | 35.01% | 77.4 MB | 25.79% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/lfu-cache/submissions/764147094/) | 26/26 | 132 ms | 87.00% | 77.3 MB | 40.46% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 分频率维护最久未用顺序

一个字典记录各键的频次和值，另一个字典按频次维护有序桶。访问命中时把键移至下一桶末尾，淘汰时从最低频桶头部取出。

### 为什么成立

同一桶的进入顺序就是这些键最近一次访问的先后次序。若访问后最低桶清空，被移动的键恰好进入下一频次，因此最低频率只需加一。

时间复杂度为 `读写均摊 O(1)`，辅助空间为 `O(C)，C 为容量`。

### 边界条件

更新已有键也算一次访问。插入全新键后最低频率重置为一，及时移除空桶控制空间。

### Python 3 · 基础解

```python
from collections import OrderedDict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = {}
        self.groups = {}
        self.low = 0

    def _touch(self, key, value):
        old, _ = self.values[key]
        bucket = self.groups[old]
        del bucket[key]
        if not bucket:
            del self.groups[old]
            if old == self.low:
                self.low += 1
        self.values[key] = (old + 1, value)
        self.groups.setdefault(old + 1, OrderedDict())[key] = None

    def get(self, key):
        if key not in self.values:
            return -1
        value = self.values[key][1]
        self._touch(key, value)
        return value

    def put(self, key, value):
        if not self.capacity:
            return
        if key in self.values:
            self._touch(key, value)
            return
        if len(self.values) == self.capacity:
            least = self.groups[self.low]
            victim, _ = least.popitem(last=False)
            del self.values[victim]
            if not least:
                del self.groups[self.low]
        self.low = 1
        self.values[key] = (1, value)
        self.groups.setdefault(1, OrderedDict())[key] = None
```

## 以可变记录配合按需建立的有序频次桶

按键保存可原地修改的值和频次，按频次维护有序字典。访问时将键移到下一桶末尾，只有目标桶不存在时才创建。

同频次桶内插入顺序正是最近一次访问顺序，最低桶最早插入的键就是应淘汰者。若访问使最低桶变空，新加入的下一桶一定成为最低桶。

时间为 读取和写入均摊 O(1)，辅助空间为 O(C)，C 为容量。更新已有键也算一次使用。移除空桶避免历史频次长期占用空间，容量为零时忽略写入。

### Python 3 · 对照解

```python
from collections import OrderedDict, defaultdict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = {}
        self.lists = defaultdict(OrderedDict)
        self.minimum = 0

    def get(self, key):
        entry = self.keys.get(key)
        if entry is None:
            return -1
        freq = entry[1]
        group = self.lists[freq]
        del group[key]
        if not group:
            del self.lists[freq]
            if freq == self.minimum:
                self.minimum += 1
        entry[1] += 1
        self.lists[freq + 1][key] = None
        return entry[0]

    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self.keys:
            self.get(key)
            self.keys[key][0] = value
            return
        if len(self.keys) == self.capacity:
            g = self.lists[self.minimum]
            victim, _ = g.popitem(last=False)
            del self.keys[victim]
            if not g:
                del self.lists[self.minimum]
        self.keys[key] = [value, 1]
        self.lists[1][key] = None
        self.minimum = 1
```

## C++ 与 Java 的实现细节

哈希表定位缓存项，另按访问次数分组，每组按最近使用顺序维护链表。命中时移到下一组，淘汰时取最低频组中最早使用的键。及时清空空组，get 和 put 期望 O(1)，空间 O(容量)。

### C++

```cpp
class LFUCache {
    struct Item {
        int value, count;
        list<int>::iterator pos;
    };
    int cap, least = 0;
    unordered_map<int, Item> items;
    unordered_map<int, list<int>> groups;
    void touch(int key, Item& v) {
        auto& old = groups[v.count];
        old.erase(v.pos);
        if (old.empty()) {
            groups.erase(v.count);
            if (v.count == least) least++;
        }
        auto& q = groups[++v.count];
        q.push_front(key);
        v.pos = q.begin();
    }

public:
    LFUCache(int capacity) : cap(capacity) {}
    int get(int key) {
        auto it = items.find(key);
        if (it == items.end()) return -1;
        touch(key, it->second);
        return it->second.value;
    }
    void put(int key, int value) {
        if (!cap) return;
        auto it = items.find(key);
        if (it != items.end()) {
            it->second.value = value;
            touch(key, it->second);
            return;
        }
        if (items.size() == cap) {
            auto& q = groups[least];
            items.erase(q.back());
            q.pop_back();
            if (q.empty()) groups.erase(least);
        }
        least = 1;
        auto& q = groups[1];
        q.push_front(key);
        items.emplace(key, Item{value, 1, q.begin()});
    }
};
```

### Java

```java
class LFUCache {
    private static class Entry {
        int val, count = 1;
        Entry(int val) {
            this.val = val;
        }
    }
    private final int cap;
    private int least;
    private final Map<Integer, Entry> items = new HashMap<>();
    private final Map<Integer, LinkedHashSet<Integer>> groups = new HashMap<>();
    public LFUCache(int capacity) {
        cap = capacity;
    }
    private void touch(int key, Entry v) {
        var old = groups.get(v.count);
        old.remove(key);
        if (old.isEmpty()) {
            groups.remove(v.count);
            if (v.count == least) least++;
        }
        groups.computeIfAbsent(++v.count, k -> new LinkedHashSet<>()).add(key);
    }
    public int get(int key) {
        Entry v = items.get(key);
        if (v == null) return -1;
        touch(key, v);
        return v.val;
    }
    public void put(int key, int value) {
        if (cap == 0) return;
        Entry v = items.get(key);
        if (v != null) {
            v.val = value;
            touch(key, v);
            return;
        }
        if (items.size() == cap) {
            var q = groups.get(least);
            int k = q.iterator().next();
            q.remove(k);
            items.remove(k);
            if (q.isEmpty()) groups.remove(least);
        }
        least = 1;
        items.put(key, new Entry(value));
        groups.computeIfAbsent(1, k -> new LinkedHashSet<>()).add(key);
    }
}
```

## 本地复核

基础解 通过 1 + 65 组、对照解 通过 1 + 65 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
