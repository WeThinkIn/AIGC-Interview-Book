# 19. 删除链表的倒数第 N 个结点

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../18/README.md) · [下一题](../20/README.md)

删除长度为 L 的链表中倒数第 n 个节点，返回可能改变的头节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764028047/) | 208/208 | 0 ms | 100.00% | 19.1 MB | 46.55% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764167353/) | 208/208 | 0 ms | 100.00% | 14.5 MB | 98.36% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764167412/) | 208/208 | 0 ms | 100.00% | 42.9 MB | 47.46% |

</div>

## 让快指针先走 n 步

在表头前添加哨兵。快指针先从哨兵走 n 步，两指针再同步前进，直到快指针位于末尾。慢指针此时指向待删节点的前驱。

### 为什么成立

快慢指针之间始终相差 n 条边。快指针在下标 L 的尾节点时，慢指针在 L−n，后继就是从后数第 n 个节点。

时间复杂度为 `O(L)`，辅助空间为 `O(1)`。

### 边界条件

删除头节点时前驱是哨兵。返回 dummy.next 可以把单节点和删除头节点归入相同逻辑。

### Python 3

```python
class Solution:
    def removeNthFromEnd(self, head, n: int):
        dummy = ListNode(0, head)
        fast = slow = dummy
        for _ in range(n):
            fast = fast.next
        while fast.next:
            fast, slow = fast.next, slow.next
        slow.next = slow.next.next
        return dummy.next
```

## C++ 与 Java 的实现细节

快指针从表头先走 n 步，慢指针从哨兵出发同步前进。快指针到空时，慢指针正好位于待删除节点的前一位。时间 O(L)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* removeNthFromEnd(ListNode* head, int n) {
        ListNode dummy(0, head);
        auto slow = &dummy;
        auto fast = head;
        while (n--) fast = fast->next;
        while (fast) {
            slow = slow->next;
            fast = fast->next;
        }
        slow->next = slow->next->next;
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode removeNthFromEnd(ListNode head, int n) {
        ListNode dummy = new ListNode(0, head), slow = dummy, fast = head;
        while (n-- > 0) fast = fast.next;
        while (fast != null) {
            slow = slow.next;
            fast = fast.next;
        }
        slow.next = slow.next.next;
        return dummy.next;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
