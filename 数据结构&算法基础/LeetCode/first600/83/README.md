# 83. 删除排序链表中的重复元素

简单 · 算法 · [原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../82/README.md) · [下一题](../84/README.md)

在有序链表中去重，让每个出现过的值只留下一个节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-list/submissions/764035630/) | 168/168 | 0 ms | 100.00% | 19.2 MB | 42.79% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保留每个相同值区间的第一个节点

选定当前节点作为该段代表，用另一个指针越过所有同值节点。把代表直接连接到下一段首节点，继续处理。

### 为什么成立

每次跳过的节点与当前代表值相同，且所有相同值均在这一段。代表节点按原顺序相连，正好给出所有不同数值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

与第 82 题的要求不同，整段重复时此处仍需保留一个节点。空表直接返回空。

### Python 3

```python
class Solution:
    def deleteDuplicates(self, head):
        node = head
        while node:
            after = node.next
            while after and after.val == node.val:
                after = after.next
            node.next = after
            node = after
        return head
```

## C++ 与 Java 的实现细节

每段保留第一个节点，只要后继值仍相同，就跳过后继。原地重接链表，时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* deleteDuplicates(ListNode* head) {
        ListNode* p = head;
        while (p != nullptr) {
            while (p->next != nullptr && p->next->val == p->val) p->next = p->next->next;
            p = p->next;
        }
        return head;
    }
};
```

### Java

```java
class Solution {
    public ListNode deleteDuplicates(ListNode head) {
        ListNode p = head;
        while (p != null) {
            while (p.next != null && p.next.val == p.val) p.next = p.next.next;
            p = p.next;
        }
        return head;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
