# 160. 相交链表

简单 · 算法 · [原题](https://leetcode.cn/problems/intersection-of-two-linked-lists/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../159/README.md) · [下一题](../161/README.md)

两条无环单链表可能共享一段尾部，找第一个共享节点，若没有则返回空。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764027811/) | 41/41 | 122 ms | 69.86% | 37.7 MB | 9.88% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 换头遍历抵消两段长度差

从两条链表的头各出发一个指针，走到空指针时切换到另一条链表的头。每轮两者各走一步，并按节点身份判断是否相遇。

### 为什么成立

若两条独有前缀长度为 a、b，共享尾长为 c，则换头后到达共同入口前都经过 a+b+c 个实际节点和一次换头。若完全不相交，两者最终同时为空。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

节点值相同不代表两条链表相交。不要用 val 相等代替指针相等。

### Python 3

```python
class Solution:
    def getIntersectionNode(self, headA, headB):
        a, b = headA, headB
        while a is not b:
            a = a.next if a else headB
            b = b.next if b else headA
        return a
```

## C++ 与 Java 的实现细节

两指针各自走到链尾后改走另一条链。两条路线长度相等，抵消独有前缀的长度差，最终在公共节点或空指针相遇。时间 O(m+n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        ListNode* a = headA;
        ListNode* b = headB;
        while (a != b) {
            a = a == nullptr ? headB : a->next;
            b = b == nullptr ? headA : b->next;
        }
        return a;
    }
};
```

### Java

```java
class Solution {
    public ListNode getIntersectionNode(ListNode headA, ListNode headB) {
        ListNode a = headA;
        ListNode b = headB;
        while (a != b) {
            a = a == null ? headB : a.next;
            b = b == null ? headA : b.next;
        }
        return a;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
