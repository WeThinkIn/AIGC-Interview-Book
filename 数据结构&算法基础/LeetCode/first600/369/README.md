# 369. 给单链表加一

中等 · 算法 · [原题](https://leetcode.cn/problems/plus-one-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../368/README.md) · [下一题](../370/README.md)

给正序存放十进制数位的单链表加一并返回结果。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0369.Plus%20One%20Linked%20List/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 定位最右边的非九数位

在表头补一位零，从左到右记住最后一个不等于九的节点。将它加一，再把后面所有节点置零。

### 为什么成立

加一只会使末尾连续的九向前进位，在第一个非九处停止。记录最后一个非九节点就确定了全部会改变的位置。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

原数全部为九时，额外头节点会变为一，作为新表头。

### Python 3

```python
class Solution:
    def plusOne(self, head):
        dummy = ListNode(0)
        dummy.next = head
        safe = p = dummy
        while p:
            if p.val != 9:
                safe = p
            p = p.next
        safe.val += 1
        p = safe.next
        while p:
            p.val = 0
            p = p.next
        return dummy if dummy.val else head
```

## C++ 与 Java 的实现细节

先找到最后一个不等于九的节点，加一后把其后所有九置零。若每位都是九，就在链头补一个一。时间 O(n)，辅助空间 O(1)，会更新原链表。

### C++

```cpp
class Solution {
public:
    ListNode* plusOne(ListNode* head) {
        ListNode* p = nullptr;
        for (ListNode* q = head; q != nullptr; q = q->next)
            if (q->val != 9) p = q;
        if (p == nullptr) {
            p = new ListNode(0);
            p->next = head;
            head = p;
        }
        p->val++;
        for (p = p->next; p != nullptr; p = p->next)
            p->val = 0;
        return head;
    }
};
```

### Java

```java
class Solution {
    public ListNode plusOne(ListNode head) {
        ListNode p = null;
        for (ListNode q = head; q != null; q = q.next)
            if (q.val != 9) p = q;
        if (p == null) {
            p = new ListNode(0);
            p.next = head;
            head = p;
        }
        p.val++;
        for (p = p.next; p != null; p = p.next)
            p.val = 0;
        return head;
    }
}
```

## 本地复核

Python 3 通过 8 项断言、C++ 通过 0 + 8 组、Java 通过 0 + 8 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
