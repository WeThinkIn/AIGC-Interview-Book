# 92. 反转链表 II

中等 · 算法 · [原题](https://leetcode.cn/problems/reverse-linked-list-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../91/README.md) · [下一题](../93/README.md)

把单链表中从 left 到 right 的闭区间原地反转。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-linked-list-ii/submissions/764036111/) | 44/44 | 0 ms | 100.00% | 19.1 MB | 82.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 反复把下一节点提到区间开头

找到 left 的前驱 before。原区间第一个节点在逐步反转时始终是已反转部分的尾部。每次取出它的下一节点，插到 before 后面。

### 为什么成立

已经反转 k 个节点时，取出下一个未处理节点并头插，就得到前 k+1 个节点的反序，区间外链路保持不变。总共只需要移动 right−left 次。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

用哨兵统一处理 left 等于 1 的情况。必须先保存移动节点，再修改原尾部的后继。

### Python 3

```python
class Solution:
    def reverseBetween(self, head, left: int, right: int):
        if left == right:
            return head
        dummy = ListNode(0, head)
        before = dummy
        for _ in range(left - 1):
            before = before.next
        tail = before.next
        for _ in range(right - left):
            node = tail.next
            tail.next = node.next
            node.next = before.next
            before.next = node
        return dummy.next
```

## C++ 与 Java 的实现细节

区间第一项最终成为尾部。固定它与区间前驱，连续把它的后继摘下并插入区间最前端。时间 O(right)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* reverseBetween(ListNode* head, int left, int right) {
        ListNode dummy(0, head);
        auto before = &dummy;
        for (int i = 1; i < left; i++) before = before->next;
        ListNode* tail = before->next;
        for (int i = left; i < right; i++) {
            ListNode* node = tail->next;
            tail->next = node->next;
            node->next = before->next;
            before->next = node;
        }
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode reverseBetween(ListNode head, int left, int right) {
        ListNode dummy = new ListNode(0, head), before = dummy;
        for (int i = 1; i < left; i++) before = before.next;
        ListNode tail = before.next;
        for (int i = left; i < right; i++) {
            ListNode node = tail.next;
            tail.next = node.next;
            node.next = before.next;
            before.next = node;
        }
        return dummy.next;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
