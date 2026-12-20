# 382. 链表随机节点

中等 · 算法 · [原题](https://leetcode.cn/problems/linked-list-random-node/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../381/README.md) · [下一题](../383/README.md)

从只读链表中等概率选取一个节点并返回其值，可能需要抽取很多次。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/linked-list-random-node/submissions/764046724/) | 8/8 | 3 ms | 98.31% | 22.6 MB | 91.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用一次遍历换取常数时间抽样

在构造函数中按链表顺序保存所有节点的值。抽样时直接在数组中随机选择一个位置。

### 为什么成立

节点与数组位置一一对应。随机下标均匀分布，重复值仍占据各自的位置，因此每个节点的机会相同。

时间复杂度为 `构造 O(n)，抽样 O(1)`，辅助空间为 `O(n)`。

### 边界条件

若链表过大无法保存，可改用蓄水池抽样。遍历到第 i 个节点时以 1/i 的概率换成该值，代价是每次抽样都要遍历链表。

### Python 3

```python
from random import choice


class Solution:
    def __init__(self, head):
        self.values = []
        while head:
            self.values.append(head.val)
            head = head.next

    def getRandom(self):
        return choice(self.values)
```

## C++ 与 Java 的实现细节

假定链表在构造后不变，先按节点复制所有值，抽样时独立选择等概率下标。重复值按节点计数。构造 O(n)，单次抽样 O(1)，空间 O(n)。若内存受限，可用蓄水池抽样把空间降为 O(1)，代价是每次都要遍历链表。

### C++

```cpp
class Solution {
    vector<int> values;
    mt19937 rng{random_device{}()};

public:
    Solution(ListNode* head) {
        for (auto p = head; p; p = p->next)
            values.push_back(p->val);
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)];
    }
};
```

### Java

```java
class Solution {
    private final ArrayList<Integer> values = new ArrayList<>();
    public Solution(ListNode head) {
        for (var p = head; p != null; p = p.next)
            values.add(p.val);
    }
    public int getRandom() {
        return values.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()));
    }
}
```

## 本地复核

Python 3 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
