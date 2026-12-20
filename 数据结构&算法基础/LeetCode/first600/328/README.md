# 328. 奇偶链表

中等 · 算法 · [原题](https://leetcode.cn/problems/odd-even-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../327/README.md) · [下一题](../329/README.md)

把奇数位置的节点移到偶数位置节点之前，两组内部保持原顺序。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/odd-even-linked-list/submissions/764044749/) | 70/70 | 1 ms | 28.46% | 20.8 MB | 84.93% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/odd-even-linked-list/submissions/764145872/) | 70/70 | 2 ms | 18.78% | 20.9 MB | 41.86% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 原地拆出奇偶位置两条链

从首节点和次节点开始，交替把后继连接到下一个同组节点。最后将奇数组的尾部接到最初的偶数组头部。

### 为什么成立

每一轮都按原链顺序为奇组和偶组各追加下一个可用节点，节点之间的相对次序不变。拼接后每个节点恰好出现一次。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

按位置分组，首节点属于奇数组。必须保留偶数组最初的表头。

### Python 3 · 基础解

```python
class Solution:
    def oddEvenList(self, head):
        if not head:
            return None
        odd = head
        even = first_even = head.next
        while even and even.next:
            odd.next = even.next
            odd = odd.next
            even.next = odd.next
            even = even.next
        odd.next = first_even
        return head
```

## 缓存下一奇数节点并重接两条链

记住偶数链的第一个节点。每轮暂存下一奇数节点，先把它接到奇数链尾，再用它原有的后继更新偶数链尾。

每轮恰好按原顺序接入下一个奇数位置和随后的偶数位置。两条链处理完毕后再连接，就不会丢失中间的节点。

时间为 O(n)，辅助空间为 O(1)。空链或单节点可直接返回。长度为奇数时，最后一次更新会令偶数链尾的后继为空。

### Python 3 · 对照解

```python
class Solution:
    def oddEvenList(self, head):
        if not head or not head.next:
            return head
        odd = head
        first = even = head.next
        while even:
            nxt = even.next
            if not nxt:
                break
            odd.next = nxt
            odd = nxt
            even.next = nxt.next
            even = even.next
        odd.next = first
        return head
```

## C++ 与 Java 的实现细节

把奇数位与偶数位节点分别串成链，保留原偶数链头。每轮接上下一对节点，最后把偶数链接到奇数链尾。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* oddEvenList(ListNode* head) {
        if (head == nullptr) return head;
        ListNode* odd = head;
        ListNode* first = head->next;
        ListNode* even = first;
        while (even != nullptr && even->next != nullptr) {
            odd->next = even->next;
            odd = odd->next;
            even->next = odd->next;
            even = even->next;
        }
        odd->next = first;
        return head;
    }
};
```

### Java

```java
class Solution {
    public ListNode oddEvenList(ListNode head) {
        if (head == null) return head;
        ListNode odd = head;
        ListNode first = head.next;
        ListNode even = first;
        while (even != null && even.next != null) {
            odd.next = even.next;
            odd = odd.next;
            even.next = odd.next;
            even = even.next;
        }
        odd.next = first;
        return head;
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
