# 21. 合并两个有序链表

简单 · 算法 · [原题](https://leetcode.cn/problems/merge-two-sorted-lists/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../20/README.md) · [下一题](../22/README.md)

把两个升序链表合成一个升序链表，复用原有节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764027971/) | 208/208 | 0 ms | 100.00% | 19 MB | 85.48% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764167473/) | 208/208 | 0 ms | 100.00% | 18.9 MB | 99.82% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764167548/) | 208/208 | 0 ms | 100.00% | 43.5 MB | 85.78% |

</div>

## 用尾指针逐个接入较小的表头

哨兵节点统一处理第一次接入。比较两条剩余链表的头，把更小的节点接到结果尾部，再推进对应指针。任意一条耗尽后直接接上另一条。

### 为什么成立

两条链表各自有序，未处理值中的最小值必然位于其中一个表头。反复选取它，就能保证已输出部分始终是最终结果的有序前缀。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

要先保留被选节点原来的后继，再改变连接。相等时先取第一条链表，可以固定同值节点的相对次序。

### Python 3

```python
class Solution:
    def mergeTwoLists(self, list1, list2):
        tail = dummy = ListNode(0)
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next, list1 = list1, list1.next
            else:
                tail.next, list2 = list2, list2.next
            tail = tail.next
        tail.next = list1 or list2
        return dummy.next
```

## C++ 与 Java 的实现细节

每次摘下两个链表头中较小的节点，某一侧耗尽后直接接上另一侧。复用输入节点，时间 O(m+n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* mergeTwoLists(ListNode* list1, ListNode* list2) {
        ListNode dummy;
        auto p = &dummy;
        while (list1 && list2) {
            auto& take = list1->val <= list2->val ? list1 : list2;
            p->next = take;
            take = take->next;
            p = p->next;
        }
        p->next = list1 ? list1 : list2;
        return dummy.next;
    }
};
```

### Java

```java
class Solution {
    public ListNode mergeTwoLists(ListNode list1, ListNode list2) {
        ListNode dummy = new ListNode(), p = dummy;
        while (list1 != null && list2 != null) {
            if (list1.val <= list2.val) {
                p.next = list1;
                list1 = list1.next;
            } else {
                p.next = list2;
                list2 = list2.next;
            }
            p = p.next;
        }
        p.next = list1 != null ? list1 : list2;
        return dummy.next;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
