# 380. O(1) 时间插入、删除和获取随机元素

中等 · 算法 · [原题](https://leetcode.cn/problems/insert-delete-getrandom-o1/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../379/README.md) · [下一题](../381/README.md)

支持插入、删除并等概率获取一个当前存在的不同元素。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1/submissions/764046574/) | 21/21 | 111 ms | 67.27% | 55.7 MB | 78.51% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1/submissions/764159430/) | 21/21 | 118 ms | 53.93% | 55.9 MB | 31.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 紧凑数组配合值到下标的哈希表

数组连续存放所有元素，哈希表保存对应下标。删除中间位置时弹出末尾元素填入空位，随后更新该元素的下标。

### 为什么成立

每次操作后，数组仍与集合中的元素一一对应且没有空洞。在所有有效下标中均匀取一个，等价于在所有元素中均匀取一个。

时间复杂度为 `每次期望 O(1)`，辅助空间为 `O(n)`。

### 边界条件

删除的正好是尾元素时没有位置需要回填，不能再向哈希表写回已经删除的元素。

### Python 3 · 基础解

```python
from random import choice


class RandomizedSet:
    def __init__(self):
        self.values = []
        self.index = {}

    def insert(self, val):
        if val in self.index:
            return False
        self.index[val] = len(self.values)
        self.values.append(val)
        return True

    def remove(self, val):
        if val not in self.index:
            return False
        i = self.index.pop(val)
        last = self.values.pop()
        if i < len(self.values):
            self.values[i] = last
            self.index[last] = i
        return True

    def getRandom(self):
        return choice(self.values)
```

## 一次哈希操作定位插入和删除位置

用 setdefault 登记新值的尾下标，用带默认值的 pop 同时查找和移除旧下标，删除中间值时用数组末项填空。

所有已有元素的下标均严格小于当前长度，返回当前长度就表示刚插入。删后仍保持无空隙的数组，均匀抽取下标即可等概率抽取元素。

时间为 各操作均摊期望 O(1)，辅助空间为 O(n)。删除下标为零的元素时不能把它当成不存在。删除末元素时跳过回填。

### Python 3 · 对照解

```python
from random import choice


class RandomizedSet:
    def __init__(self):
        self.data = []
        self.pos = {}

    def insert(self, val):
        i = self.pos.setdefault(val, len(self.data))
        if i < len(self.data):
            return False
        self.data.append(val)
        return True

    def remove(self, val):
        i = self.pos.pop(val, None)
        if i is None:
            return False
        last = self.data.pop()
        if val != last:
            self.pos[last] = i
            self.data[i] = last
        return True

    def getRandom(self):
        return choice(self.data)
```

## C++ 与 Java 的实现细节

数组支持等概率按下标抽取，哈希表由值反查位置。删除先用尾元素覆盖空位，再修改被搬动元素的位置。三种操作期望 O(1)，空间 O(n)。

### C++

```cpp
class RandomizedSet {
    vector<int> values;
    unordered_map<int, int> ids;
    mt19937 rng{random_device{}()};

public:
    bool insert(int val) {
        if (!ids.emplace(val, values.size()).second) return false;
        values.push_back(val);
        return true;
    }
    bool remove(int val) {
        auto p = ids.find(val);
        if (p == ids.end()) return false;
        int i = p->second;
        values[i] = values.back();
        ids[values[i]] = i;
        values.pop_back();
        ids.erase(p);
        return true;
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)];
    }
};
```

### Java

```java
class RandomizedSet {
    private final ArrayList<Integer> values = new ArrayList<>();
    private final Map<Integer, Integer> ids = new HashMap<>();
    public boolean insert(int val) {
        if (ids.putIfAbsent(val, values.size()) != null) return false;
        values.add(val);
        return true;
    }
    public boolean remove(int val) {
        Integer i = ids.remove(val);
        if (i == null) return false;
        int last = values.remove(values.size() - 1);
        if (i < values.size()) {
            values.set(i, last);
            ids.put(last, i);
        }
        return true;
    }
    public int getRandom() {
        return values.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()));
    }
}
```

## 本地复核

基础解 通过 1 + 90 组、对照解 通过 1 + 90 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
