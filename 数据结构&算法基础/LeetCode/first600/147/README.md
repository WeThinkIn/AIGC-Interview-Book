# 147. 对链表进行插入排序

中等 · 算法 · [原题](https://leetcode.cn/problems/insertion-sort-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../146/README.md) · [下一题](../148/README.md)

用插入排序重排链表，返回排序后的头节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/insertion-sort-list/submissions/764038308/) | 19/19 | 34 ms | 83.76% | 21.1 MB | 15.90% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在有序前缀中稳定插入节点

用尾指针界定有序前缀。下一个值足够大就直接扩展前缀，否则从哨兵开始找到首个较大值，把待处理节点摘下后插到它前面。

### 为什么成立

原前缀有序，插入点左侧都不大于新值，右侧都大于新值。每次操作都让有序前缀多一个节点，且相同值维持原有次序。

时间复杂度为 `O(n²)，已有序时为 O(n)`，辅助空间为 `O(1)`。

### 边界条件

发生向前插入时，有序前缀的最后一个节点没有变化，此时不能再推进尾指针。

### Python 3

```python
class Solution:
    def insertionSortList(self, head):
        if not head:
            return None
        dummy = ListNode(0, head)
        tail = head
        while tail.next:
            node = tail.next
            if tail.val <= node.val:
                tail = node
                continue
            prev = dummy
            while prev.next.val <= node.val:
                prev = prev.next
            tail.next = node.next
            node.next = prev.next
            prev.next = node
        return dummy.next
```

## C++ 与 Java 的实现细节

用指针标记有序前缀末尾。若新节点已经有序就直接前进，否则在前缀中找到插入位置，摘下后原地插入。最坏时间 O(n²)，有序输入 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* insertionSortList(ListNode* head) {
        if (head == nullptr) return head;
        ListNode dummy(0, head);
        ListNode* last = head;
        while (last->next != nullptr) {
            ListNode* node = last->next;
            if (last->val <= node->val) {
                last = node;
                continue;
            }
            ListNode* p = &dummy;
            while (p->next->val <= node->val) p = p->next;
            last->next = node->next;
            node->next = p->next;
            p->next = node;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode insertionSortList(ListNode head) {
        if (head == null)
            return head;
        ListNode dummy = new ListNode(0, head);
        ListNode last = head;
        while (last.next != null) {
            ListNode node = last.next;
            if (last.val <= node.val) {
                last = node;
                continue;
            }
            ListNode p = dummy;
            while (p.next.val <= node.val) p = p.next;
            last.next = node.next;
            node.next = p.next;
            p.next = node;
        }
        return dummy.next;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
