# 86. 分隔链表

中等 · 算法 · [原题](https://leetcode.cn/problems/partition-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../85/README.md) · [下一题](../87/README.md)

把值小于 x 的节点移到其余节点之前，并分别保留两组原有的相对顺序。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/partition-list/submissions/764035748/) | 169/169 | 0 ms | 100.00% | 19.2 MB | 41.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按条件尾插到两条链表

维护两个哨兵和对应尾指针。沿原链表读取节点，按照是否严格小于 x 接到不同尾部，最后拼接两条链。

### 为什么成立

每个节点只接入所属组一次。尾插保证同组中的先后顺序与遍历顺序一致，拼接后满足分隔条件。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

第二条链的尾节点必须断开原来的后继，否则它可能重新指向第一条链而形成环。等于 x 的节点属于第二组。

### Python 3

```python
class Solution:
    def partition(self, head, x: int):
        small, large = ListNode(), ListNode()
        a, b = small, large
        while head:
            if head.val < x:
                a.next = head
                a = head
            else:
                b.next = head
                b = head
            head = head.next
        b.next = None
        a.next = large.next
        return small.next
```

## C++ 与 Java 的实现细节

按原顺序把节点追加到小于阈值和其余两条链上，先清空第二条链的尾指针，再连接两段，可避免旧指针形成环。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* partition(ListNode* head, int x) {
        ListNode small, large;
        ListNode *a = &small, *b = &large;
        while (head != nullptr) {
            if (head->val < x) {
                a->next = head;
                a = head;
            } else {
                b->next = head;
                b = head;
            }
            head = head->next;
        }
        b->next = nullptr;
        a->next = large.next;
        return small.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode partition(ListNode head, int x) {
        ListNode small = new ListNode(), large = new ListNode(), a = small, b = large;
        while (head != null) {
            if (head.val < x) {
                a.next = head;
                a = head;
            } else {
                b.next = head;
                b = head;
            }
            head = head.next;
        }
        b.next = null;
        a.next = large.next;
        return small.next;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
