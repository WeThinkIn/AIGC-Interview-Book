# 170. 两数之和 III - 数据结构设计

简单 · 算法 · [原题](https://leetcode.cn/problems/two-sum-iii-data-structure-design/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../169/README.md) · [下一题](../171/README.md)

支持不断加入数字和查询是否有两个不同位置的数能组成目标和。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0170.Two%20Sum%20III%20-%20Data%20structure%20design/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按频次表检查补数是否足够

按数值保存频次。查询时遍历已有的值，计算另一项应有的数值，再检查频次是否足够。

### 为什么成立

每一对候选都能从其中一项唯一确定另一项。两数相同时必须已有至少两个副本，其余情况下只需查到补数。

时间复杂度为 `添加期望 O(1)，查询期望 O(u)`，辅助空间为 `O(u)，u 为不同整数数目`。

### 边界条件

空表和只有一项的表无法构成数对。相同数值重复加入会增加可用次数。

### Python 3

```python
class TwoSum:
    def __init__(self):
        self.count = {}

    def add(self, number):
        self.count[number] = self.count.get(number, 0) + 1

    def find(self, value):
        for x in self.count:
            y = value - x
            if self.count.get(y, 0) > (x == y):
                return True
        return False
```

## C++ 与 Java 的实现细节

按值保存出现次数。查询时枚举当前数并找补数，若补数相同必须至少出现两次。用 64 位计算差值避免回绕。不同数值有 d 个时，插入期望 O(1)，查询期望 O(d)，空间 O(d)。

### C++

```cpp
class TwoSum {
    unordered_map<long long, int> count;

public:
    void add(int number) {
        count[number]++;
    }
    bool find(int value) {
        for (auto [a, c] : count) {
            long long b = value - a;
            if (a == b ? c >= 2 : count.count(b) > 0) return true;
        }
        return false;
    }
};
```

### Java

```java
class TwoSum {
    private final Map<Long, Integer> count = new HashMap<>();
    public void add(int number) {
        count.merge((long) number, 1, Integer::sum);
    }
    public boolean find(int value) {
        for (var e : count.entrySet()) {
            long a = e.getKey(), b = value - a;
            if (a == b ? e.getValue() >= 2 : count.containsKey(b)) return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2450 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
