# 381. O(1) 时间插入、删除和获取随机元素 - 允许重复

困难 · 算法 · [原题](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../380/README.md) · [下一题](../382/README.md)

实现允许重复值的集合，支持增加、删除一次出现和等概率抽取一个存储位置。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/submissions/764046641/) | 33/33 | 231 ms | 24.66% | 99.7 MB | 13.70% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/submissions/764146684/) | 33/33 | 228 ms | 26.03% | 88.3 MB | 24.66% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 为每个值保存全部下标，删除时用尾元素补位

每个出现都占用数组中的一个槽位。一个值可能出现多次，用集合记录它的所有下标。删除时弹出一个下标，把数组末项移到这里，并同步更新对应集合。

### 为什么成立

数组始终紧凑，位置集合恰好列出每个值的全部出现。均匀选择下标时，某值被抽中的概率自然与其出现次数成正比。

时间复杂度为 `各操作期望摊还 O(1)`，辅助空间为 `O(n)`。

### 边界条件

若尾项与被删除的值相等，两个下标集合是同一个对象。先修正尾项的位置，再决定是否删去整个集合。

### Python 3 · 基础解

```python
from random import choice


class RandomizedCollection:
    def __init__(self):
        self.data = []
        self.where = {}

    def insert(self, val):
        positions = self.where.setdefault(val, set())
        positions.add(len(self.data))
        self.data.append(val)
        return len(positions) == 1

    def remove(self, val):
        if val not in self.where:
            return False
        slots = self.where[val]
        pos = slots.pop()
        last = self.data.pop()
        if pos < len(self.data):
            dest = self.where[last]
            dest.remove(len(self.data))
            dest.add(pos)
            self.data[pos] = last
        if not slots:
            del self.where[val]
        return True

    def getRandom(self):
        return choice(self.data)
```

## 双向下标维护重复值的位置

按值分组记录其在主数组中的位置。主数组每项额外保存它在分组列表里的下标。删除时用末项填坑，通过下标直接修正末项对应的位置。

主数组每个位置恰好对应一个分组槽位，交换后只需修正被移动项的槽位。随机选择主数组位置使每个副本的抽中概率相同。

时间为 插入、删除均摊期望 O(1)，采样 O(1) 期望，辅助空间为 O(n)。移出的值与末项相同时，两者可以是不同副本。应先从分组尾部删除指定副本，再更新移动项。

### Python 3 · 对照解

```python
from random import choice


class RandomizedCollection:
    def __init__(self):
        self.values = []
        self.offset = []
        self.positions = {}

    def insert(self, val):
        pos = self.positions.setdefault(val, [])
        self.offset.append(len(pos))
        pos.append(len(self.values))
        self.values.append(val)
        return len(pos) == 1

    def remove(self, val):
        pos = self.positions.get(val)
        if not pos:
            return False
        i = pos.pop()
        v, j = self.values.pop(), self.offset.pop()
        if i < len(self.values):
            self.values[i], self.offset[i] = v, j
            self.positions[v][j] = i
        if not pos:
            del self.positions[val]
        return True

    def getRandom(self):
        return choice(self.values)
```

## C++ 与 Java 的实现细节

给每个值维护一组位置，数组中的每份副本也反向记录自己在位置组内的下标。先删位置组末项，再把全局尾元素搬进空位并修复反向索引。重复值按出现次数抽取，操作期望 O(1)，空间 O(n)。

### C++

```cpp
class RandomizedCollection {
    vector<pair<int, int>> values;
    unordered_map<int, vector<int>> ids;
    mt19937 rng{random_device{}()};

public:
    bool insert(int val) {
        auto& group = ids[val];
        values.emplace_back(val, group.size());
        group.push_back(values.size() - 1);
        return group.size() == 1;
    }
    bool remove(int val) {
        auto p = ids.find(val);
        if (p == ids.end()) return false;
        auto& group = p->second;
        int k = group.back();
        group.pop_back();
        if (k + 1 != values.size()) {
            auto [v, i] = values.back();
            values[k] = values.back();
            ids[v][i] = k;
        }
        values.pop_back();
        if (group.empty()) ids.erase(p);
        return true;
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)].first;
    }
};
```

### Java

```java
class RandomizedCollection {
    private final ArrayList<int[]> values = new ArrayList<>();
    private final Map<Integer, List<Integer>> ids = new HashMap<>();
    public boolean insert(int val) {
        var group = ids.computeIfAbsent(val, x -> new ArrayList<>());
        values.add(new int[] {val, group.size()});
        group.add(values.size() - 1);
        return group.size() == 1;
    }
    public boolean remove(int val) {
        var group = ids.get(val);
        if (group == null) return false;
        int k = group.remove(group.size() - 1);
        int[] tail = values.remove(values.size() - 1);
        if (k < values.size()) {
            values.set(k, tail);
            ids.get(tail[0]).set(tail[1], k);
        }
        if (group.isEmpty()) ids.remove(val);
        return true;
    }
    public int getRandom() {
        return values.get(
            java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()))[0];
    }
}
```

## 本地复核

基础解 通过 1 + 46 组、对照解 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
