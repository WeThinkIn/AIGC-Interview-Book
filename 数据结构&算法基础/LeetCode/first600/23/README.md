# 23. 合并 K 个升序链表

困难 · 算法 · [原题](https://leetcode.cn/problems/merge-k-sorted-lists/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../22/README.md) · [下一题](../24/README.md)

合并 k 条升序链表，共有 n 个节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764028292/) | 135/135 | 10 ms | 72.32% | 22.7 MB | 25.57% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764167743/) | 135/135 | 1 ms | 76.24% | 17.6 MB | 99.54% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764167797/) | 135/135 | 1 ms | 99.98% | 46.2 MB | 23.00% |

</div>

## 小根堆只保存每条链的首个候选

把每条非空链表的表头、所属链编号和节点引用放入小根堆。取出堆顶节点后，如果其后还有节点，用后继直接替换堆顶，否则弹出。

### 为什么成立

每条链中未处理的最小值一定在表头。堆顶因此等于所有尚未处理元素中的最小值。每条链最多贡献一个堆元素，操作规模由 k 决定。

时间复杂度为 `O(k + n log(k+1))`，辅助空间为 `O(k)`。

### 边界条件

值相同时元组需要可比较的第二关键字。使用链编号可以避免 Python 直接比较两个 ListNode 对象。

### Python 3

```python
from heapq import heapify, heappop, heapreplace


class Solution:
    def mergeKLists(self, lists):
        heap = [(head.val, i, head) for i, head in enumerate(lists) if head]
        heapify(heap)
        dummy = tail = ListNode(0)
        while heap:
            _, i, node = heap[0]
            if node.next:
                heapreplace(heap, (node.next.val, i, node.next))
            else:
                heappop(heap)
            tail.next = node
            tail = node
        return dummy.next
```

## C++ 与 Java 的实现细节

按 1、2、4 倍增两条链表的间距，逐轮原地归并，每个节点每轮只处理一次。N 个节点和 k 条链表的时间为 O(k+N log(k+1))，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        if (lists.empty()) return nullptr;
        for (int d = 1; d < lists.size(); d *= 2)
            for (int i = 0; i + d < lists.size(); i += 2 * d) {
                ListNode dummy;
                auto p = &dummy, a = lists[i], b = lists[i + d];
                while (a && b) {
                    auto& take = a->val <= b->val ? a : b;
                    p->next = take;
                    take = take->next;
                    p = p->next;
                }
                p->next = a ? a : b;
                lists[i] = dummy.next;
            }
        return lists[0];
    }
};
```

### Java

```java
class Solution {
    private ListNode merge(ListNode a, ListNode b) {
        ListNode dummy = new ListNode(), p = dummy;
        while (a != null && b != null) {
            if (a.val <= b.val) {
                p.next = a;
                a = a.next;
            } else {
                p.next = b;
                b = b.next;
            }
            p = p.next;
        }
        p.next = a == null ? b : a;
        return dummy.next;
    }
    public ListNode mergeKLists(ListNode[] lists) {
        if (lists.length == 0)
            return null;
        for (int d = 1; d < lists.length; d *= 2)
            for (int i = 0; i + d < lists.length; i += 2 * d)
                lists[i] = merge(lists[i], lists[i + d]);
        return lists[0];
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
