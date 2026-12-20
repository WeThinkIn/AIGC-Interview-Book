# 146. LRU 缓存

Hot 100 · 第 35 题 · 链表

中等 · 算法 · [原题](https://leetcode.cn/problems/lru-cache/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../23/README.md) · [下一题](../94/README.md)

维护容量为 c 的键值缓存。命中读取、更新已有键和写入新键都会刷新访问顺序。超过容量时淘汰最久未使用的键。未命中返回 -1。

**数据范围与要求**　容量为 1 到 3,000，键为 0 到 10,000，值为 0 到 100,000。读写合计最多 200,000 次，两种操作均要求平均 O(1) 时间。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 54.40 个百分点，内存击败率低 55.86 个百分点。若优先内存，可看[第三解](extended.py)。

C++ 本次推荐[第三解](extended.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 3.81 个百分点，内存击败率低 21.73 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764025988/) | 23/23 | 19 ms | 84.10% | 28.9 MB | 41.84% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764026631/) | 23/23 | 18 ms | 85.36% | 28.9 MB | 42.42% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764237457/) | 23/23 | 31 ms | 30.97% | 28.5 MB | 98.28% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764166392/) | 23/23 | 12 ms | 78.73% | 47.1 MB | 16.45% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764228593/) | 23/23 | 21 ms | 25.53% | 46.4 MB | 99.30% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764237480/) | 23/23 | 7 ms | 96.14% | 46.4 MB | 99.30% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764166451/) | 23/23 | 14 ms | 95.89% | 57.9 MB | 43.84% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764228640/) | 23/23 | 13 ms | 99.70% | 58 MB | 22.11% |

</div>

## 按最近访问顺序维护有序字典

让 OrderedDict 的左端表示最久未用，右端表示最近使用。读取命中和覆盖写入都调用 move_to_end，新增时直接追加到末尾，超出容量后用 popitem(last=False) 删除左端。

容量为 2 时，依次写入 A、B，顺序是 [A, B]。覆盖 A 后应变成 [B, A]。此时写入 C 必须淘汰 B，得到 [A, C]。

### 手推一例

输入为 `操作 = ["LRUCache","put","put","get","put","get","get"]`，`参数 = [[2],[1,10],[2,20],[1],[3,30],[2],[1]]`。

逐步返回值（含构造操作） `[null,null,null,10,null,-1,10]`。

前两次写入后，键 1 最久未访问。读取 1 会把它移到最近访问的位置。再写入 3 时，淘汰的是键 2，因此随后查 2 得 −1，查 1 仍得 10。

### 为什么成立

初始顺序为空。每次只把本次实际访问的键移到右端，其余键的相对顺序不变，因此整张表始终按访问时间从旧到新排列。左端自然是溢出时唯一应该删除的键。未命中不改变顺序。

时间复杂度为 `每次期望 O(1)`，辅助空间为 `O(c)`。

哈希表定位键，有序结构维护前后关系。按哈希查找的平均代价和表扩容的摊销代价计算，读写为常数级。若面试要求手写底层结构，用字典保存节点引用，再用双向链表完成摘除和尾插。

### 边界条件

普通字典覆盖旧键时不会自动把它挪到末尾。测试以列表维护访问顺序，在 7 种容量下执行共 21,000 次随机读写，并检查每次读出的值。

### 如何选解法

按键定位节点与维护访问先后是两个独立动作。哈希表负责前者，双向链表让已知节点在常数时间内移到表头。按容量预留槽位可以复用被淘汰的节点，减少频繁分配。容量很小而键域很大时，按整个键域建表的代价可能超过缓存本身。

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

## Python 3 · 把键本身当作双向链表的下标

题面规定键在 0 到 10000 之间，值始终非负。用三张数组分别存前驱、后继和值，以 −1 标记缺失值，10001 作为哨兵。哨兵的后继是最久未用的键，前驱是刚访问的键。命中时先从原位置摘下，再移到尾部。新增键超过容量时只需移除表头，容量为 1 也适用。设键的取值数为 U，初始化时间与空间均为 O(U)，每次操作最坏 O(1)。这种写法不需要散列和节点对象，但在容量很小或键很稀疏时仍会预留整张表。

### Python 3 · 第三解

```python
class LRUCache:
    def __init__(self, capacity):
        self.free = capacity
        self.values = [-1] * 10001
        self.prev = [10001] * 10002
        self.next = [10001] * 10002

    def _recent(self, key):
        prev, nxt = self.prev, self.next
        if nxt[key] == 10001:
            return
        left, right = prev[key], nxt[key]
        nxt[left], prev[right] = right, left
        tail = prev[10001]
        nxt[tail], prev[key] = key, tail
        nxt[key], prev[10001] = 10001, key

    def get(self, key):
        value = self.values[key]
        if value != -1:
            self._recent(key)
        return value

    def put(self, key, value):
        if self.values[key] != -1:
            self._recent(key)
        else:
            prev, nxt = self.prev, self.next
            if self.free:
                self.free -= 1
            else:
                old = nxt[10001]
                self.values[old] = -1
                first = nxt[old]
                nxt[10001], prev[first] = first, 10001
            tail = prev[10001]
            nxt[tail], prev[key] = key, tail
            nxt[key], prev[10001] = 10001, key
        self.values[key] = value
```

## C++ 与 Java 的实现细节

C++ 让哈希表指向双向链表迭代器，用 splice 移到表头。Java 开启 LinkedHashMap 的访问顺序，超出容量就删除最久未访问的键。两种操作期望 O(1)，空间 O(容量)。

### C++ · 基础解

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

## C++ · 固定槽位复用被淘汰的链表节点

用编号为零的槽位充当循环双向链表的哨兵，哈希表将键映射到其余槽位。命中时将对应槽位移到表头，满容量时移除表尾的旧键并复用该槽位。这样不必在每次淘汰时重新分配链表节点。构造时间 O(capacity)，读写平均时间 O(1)，辅助空间 O(capacity)。

### C++ · 对照解

```cpp
class LRUCache {
    struct Entry {
        int key = 0, value = 0, prev = 0, next = 0;
    };
    vector<Entry> nodes;
    unordered_map<int, int> index;
    void detach(int id) {
        int p = nodes[id].prev, q = nodes[id].next;
        nodes[p].next = q;
        nodes[q].prev = p;
    }
    void front(int id) {
        int old = nodes[0].next;
        nodes[id].prev = 0;
        nodes[id].next = old;
        nodes[old].prev = id;
        nodes[0].next = id;
    }

public:
    LRUCache(int capacity) : nodes(capacity + 1) {
        index.reserve(capacity);
    }
    int get(int key) {
        auto it = index.find(key);
        if (it == index.end()) return -1;
        int id = it->second;
        detach(id);
        front(id);
        return nodes[id].value;
    }
    void put(int key, int value) {
        auto it = index.find(key);
        int id;
        if (it != index.end()) {
            id = it->second;
            detach(id);
        } else {
            if (index.size() + 1 == nodes.size()) {
                id = nodes[0].prev;
                detach(id);
                index.erase(nodes[id].key);
            } else
                id = index.size() + 1;
            nodes[id].key = key;
            index[key] = id;
        }
        nodes[id].value = value;
        front(id);
    }
};
```

## C++ · 用键直接定位缓存槽位

本题键的范围为 0 到 10000，容量最多 3000。用无符号短整数记录键所在的槽号，0 表示缺失。缓存本体是一组预分配的双向链表节点，0 号槽同时作为首尾哨兵。命中时把节点挪到表头，插入且满载时复用尾节点并清空旧键的映射。每次 get 与 put 最坏时间都是 O(1)。设键的取值数为 U，容量为 C，构造时间和空间均为 O(U+C)。如果键可取任意整数，就应改回哈希表。

### C++ · 第三解

```cpp
class LRUCache {
    struct Entry {
        int key = 0, value = 0, prev = 0, next = 0;
    };
    unsigned short slot[10001]{};
    vector<Entry> nodes;
    int count = 0;

    void unlinkNode(int i) {
        int a = nodes[i].prev, b = nodes[i].next;
        nodes[a].next = b;
        nodes[b].prev = a;
    }
    void placeFirst(int i) {
        int first = nodes[0].next;
        nodes[i].prev = 0;
        nodes[i].next = first;
        nodes[first].prev = i;
        nodes[0].next = i;
    }

public:
    LRUCache(int capacity) : nodes(capacity + 1) {}
    int get(int key) {
        int i = slot[key];
        if (!i) return -1;
        if (nodes[0].next != i) {
            unlinkNode(i);
            placeFirst(i);
        }
        return nodes[i].value;
    }
    void put(int key, int value) {
        int i = slot[key];
        if (i) {
            unlinkNode(i);
        } else {
            if (count + 1 == nodes.size()) {
                i = nodes[0].prev;
                slot[nodes[i].key] = 0;
                unlinkNode(i);
            } else {
                i = ++count;
            }
            nodes[i].key = key;
            slot[key] = i;
        }
        nodes[i].value = value;
        placeFirst(i);
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 固定槽位复用被淘汰的链表节点

用编号为零的槽位充当循环双向链表的哨兵，哈希表将键映射到其余槽位。命中时将对应槽位移到表头，满容量时移除表尾的旧键并复用该槽位。这样不必在每次淘汰时重新分配链表节点。构造时间 O(capacity)，读写平均时间 O(1)，辅助空间 O(capacity)。

### Java · 对照解

```java
class LRUCache {
    private final int[] keys, values, prev, next;
    private final Map<Integer, Integer> index;
    public LRUCache(int capacity) {
        keys = new int[capacity + 1];
        values = new int[capacity + 1];
        prev = new int[capacity + 1];
        next = new int[capacity + 1];
        index = new HashMap<>(capacity * 2);
    }
    private void detach(int id) {
        int p = prev[id], q = next[id];
        next[p] = q;
        prev[q] = p;
    }
    private void front(int id) {
        int old = next[0];
        prev[id] = 0;
        next[id] = old;
        prev[old] = id;
        next[0] = id;
    }
    public int get(int key) {
        Integer id = index.get(key);
        if (id == null) return -1;
        detach(id);
        front(id);
        return values[id];
    }
    public void put(int key, int value) {
        Integer id = index.get(key);
        if (id != null)
            detach(id);
        else {
            if (index.size() + 1 == keys.length) {
                id = prev[0];
                detach(id);
                index.remove(keys[id]);
            } else
                id = index.size() + 1;
            keys[id] = key;
            index.put(key, id);
        }
        values[id] = value;
        front(id);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 1 + 45 组、Python 3 · 对照解 通过 1 + 45 组、Python 3 · 第三解 通过 1 + 45 组、C++ · 基础解 通过 1 + 4 组、C++ · 对照解 通过 1 + 4 组、C++ · 第三解 通过 1 + 4 组、Java · 基础解 通过 1 + 4 组、Java · 对照解 通过 1 + 4 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 200,000 次操作用于[专项测试](../check_design.py)。在 Hot 100 目录运行 `python3 -B check_design.py --only 146` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
