# 146. LRU 缓存

中等 · 算法 · [原题](https://leetcode.cn/problems/lru-cache/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../145/README.md) · [下一题](../147/README.md)

维护容量为 c 的键值缓存。命中读取、更新已有键和写入新键都会刷新访问顺序。超过容量时淘汰最久未使用的键。未命中返回 -1。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764025988/) | 23/23 | 19 ms | 84.10% | 28.9 MB | 41.84% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764026631/) | 23/23 | 18 ms | 85.36% | 28.9 MB | 42.42% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764166392/) | 23/23 | 12 ms | 78.73% | 47.1 MB | 16.45% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764166451/) | 23/23 | 14 ms | 95.89% | 57.9 MB | 43.84% |

</div>

## 按最近访问顺序维护有序字典

让 OrderedDict 的左端表示最久未用，右端表示最近使用。读取命中和覆盖写入都调用 move_to_end，新增时直接追加到末尾，超出容量后用 popitem(last=False) 删除左端。

容量为 2 时，依次写入 A、B，顺序是 [A, B]。覆盖 A 后应变成 [B, A]。此时写入 C 必须淘汰 B，得到 [A, C]。

### 为什么成立

初始顺序为空。每次只把本次实际访问的键移到右端，其余键的相对顺序不变，因此整张表始终按访问时间从旧到新排列。左端自然是溢出时唯一应该删除的键。未命中不改变顺序。

时间复杂度为 `每次期望 O(1)`，辅助空间为 `O(c)`。

哈希表定位键，有序结构维护前后关系。按哈希查找的平均代价和表扩容的摊销代价计算，读写为常数级。若面试要求手写底层结构，用字典保存节点引用，再用双向链表完成摘除和尾插。

### 边界条件

普通字典覆盖旧键时不会自动把它挪到末尾。测试以列表维护访问顺序，在 7 种容量下执行共 21,000 次随机读写，并检查每次读出的值。

### Python 3 · 基础解

```python
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.values = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.values:
            return -1
        self.values.move_to_end(key)
        return self.values[key]

    def put(self, key: int, value: int) -> None:
        if key in self.values:
            self.values.move_to_end(key)
        self.values[key] = value
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
```

## 手写双向链表并复用淘汰节点

字典定位节点，双向链表按新旧排列。命中时摘下并接到尾部，容量满时取最旧节点，先删除它在字典中的旧键，再写入新键和值。平均每次读写 O(1)，容量为 c 时占用 O(c) 空间。

### Python 3 · 对照解

```python
class _Entry:
    __slots__ = ("key", "value", "previous", "following")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.previous = None
        self.following = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.by_key = {}
        self.first, self.last = _Entry(None, None), _Entry(None, None)
        self.first.following = self.last
        self.last.previous = self.first

    def _remove(self, node):
        node.previous.following = node.following
        node.following.previous = node.previous

    def _append(self, node):
        node.previous = self.last.previous
        node.following = self.last
        self.last.previous.following = node
        self.last.previous = node

    def get(self, key: int) -> int:
        node = self.by_key.get(key)
        if node is None:
            return -1
        self._remove(node)
        self._append(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self.by_key.get(key)
        if node is None:
            if len(self.by_key) == self.capacity:
                # 复用被淘汰的节点，减少缓存反复满载时的小对象分配。
                node = self.first.following
                self._remove(node)
                del self.by_key[node.key]
                node.key = key
                node.value = value
            else:
                node = _Entry(key, value)
            self.by_key[key] = node
        else:
            self._remove(node)
            node.value = value
        self._append(node)
```

## C++ 与 Java 的实现细节

C++ 让哈希表指向双向链表迭代器，用 splice 移到表头。Java 开启 LinkedHashMap 的访问顺序，超出容量就删除最久未访问的键。两种操作期望 O(1)，空间 O(容量)。

### C++

```cpp
class LRUCache {
    using Entry = list<pair<int, int>>;
    Entry recent;
    unordered_map<int, Entry::iterator> at;
    int limit;

public:
    LRUCache(int capacity) : limit(capacity) { at.reserve(capacity); }
    int get(int key) {
        auto it = at.find(key);
        if (it == at.end()) return -1;
        recent.splice(recent.begin(), recent, it->second);
        return it->second->second;
    }
    void put(int key, int value) {
        auto it = at.find(key);
        if (it != at.end()) {
            it->second->second = value;
            recent.splice(recent.begin(), recent, it->second);
            return;
        }
        if (recent.size() == limit) {
            at.erase(recent.back().first);
            recent.pop_back();
        }
        recent.emplace_front(key, value);
        at[key] = recent.begin();
    }
};
```

### Java

```java
class LRUCache {
    private final LinkedHashMap<Integer, Integer> map;
    private final int limit;
    public LRUCache(int capacity) {
        limit = capacity;
        map = new LinkedHashMap<>(capacity, 0.75f, true);
    }
    public int get(int key) {
        return map.getOrDefault(key, -1);
    }
    public void put(int key, int value) {
        map.put(key, value);
        if (map.size() > limit)
            map.remove(map.keySet().iterator().next());
    }
}
```

## 本地复核

基础解 通过 1 + 45 组、对照解 通过 1 + 45 组、C++ 通过 1 + 4 组、Java 通过 1 + 4 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
