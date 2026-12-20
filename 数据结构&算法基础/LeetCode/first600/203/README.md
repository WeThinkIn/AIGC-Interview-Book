# 203. 移除链表元素

简单 · 算法 · [原题](https://leetcode.cn/problems/remove-linked-list-elements/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../202/README.md) · [下一题](../204/README.md)

从单链表中移除所有等于指定值的节点，保留其余节点的原顺序。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/remove-linked-list-elements/submissions/764042238/) | 66/66 | 1 ms | 68.78% | 22 MB | 77.22% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/remove-linked-list-elements/submissions/764158776/) | 66/66 | 0 ms | 100.00% | 22 MB | 73.50% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 哨兵统一处理头部删除

把哨兵放在表头前面，维护已保留部分的末尾。其下一个节点命中目标时直接跨过，否则将末尾移到该节点。

### 为什么成立

游标之前的节点始终已检查且无需删除。每轮恰好处理一个原节点，只有需要保留时才延长已确认的部分。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

连续命中目标时前驱应保持不动。全部被删后哨兵会指向空节点。

### Python 3 · 基础解

```python
class Solution:
    def removeElements(self, head, val):
        dummy = ListNode(0, head)
        prev = dummy
        while prev.next:
            if prev.next.val == val:
                prev.next = prev.next.next
            else:
                prev = prev.next
        return dummy.next
```

## 先确定首个保留节点，再顺次串接

跳过开头的连续目标值，以第一个保留节点为结果起点。后续扫描只在遇到需要保留的节点时把它接到尾部。

尾指针前始终是原链表中已经遇到的全部非目标节点，且相对次序不变。最后断开尾指针的旧后继即可去掉尾部目标段。

时间为 O(n)，辅助空间为 O(1)。全被删除时直接返回空链表。所有保留节点均复用原对象。

### Python 3 · 对照解

```python
class Solution:
    def removeElements(self, head, val):
        while head and head.val == val:
            head = head.next
        if not head:
            return None
        tail = head
        p = head.next
        while p:
            if p.val != val:
                tail.next = p
                tail = p
            p = p.next
        tail.next = None
        return head
```

## C++ 与 Java 的实现细节

让前驱始终指向已保留的最后节点，遇到待删除值时跳过它并继续检查新后继。哨兵能处理连续删除表头的情况。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* removeElements(ListNode* head, int val) {
        ListNode dummy(0, head);
        auto prev = &dummy;
        while (prev->next != nullptr) {
            if (prev->next->val == val)
                prev->next = prev->next->next;
            else
                prev = prev->next;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode removeElements(ListNode head, int val) {
        ListNode dummy = new ListNode(0, head), prev = dummy;
        while (prev.next != null) {
            if (prev.next.val == val)
                prev.next = prev.next.next;
            else
                prev = prev.next;
        }
        return dummy.next;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
