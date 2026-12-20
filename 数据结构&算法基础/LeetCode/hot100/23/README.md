# 23. 合并 K 个升序链表

Hot 100 · 第 34 题 · 链表

困难 · 算法 · [原题](https://leetcode.cn/problems/merge-k-sorted-lists/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../148/README.md) · [下一题](../146/README.md)

合并 k 条升序链表，共有 n 个节点。

**数据范围与要求**　有 0 到 10,000 条有序链，每条最多 500 个节点，节点总数不超过 10,000。值域为 −10,000 到 10,000，共 20,001 种可能取值。

Python 3 本次推荐[第三解](extended.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 47.98 个百分点，内存击败率低 12.54 个百分点。官网显示的内存均为 46.2 MB，此处按击败率区分。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764028292/) | 135/135 | 10 ms | 72.32% | 22.7 MB | 25.57% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764186853/) | 135/135 | 10 ms | 72.38% | 22.6 MB | 40.10% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764237408/) | 135/135 | 4 ms | 98.83% | 22.6 MB | 42.87% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764167743/) | 135/135 | 1 ms | 76.24% | 17.6 MB | 99.54% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764230105/) | 135/135 | 4 ms | 46.62% | 18.1 MB | 65.30% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764237437/) | 135/135 | 9 ms | 23.67% | 37.6 MB | 5.01% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764167797/) | 135/135 | 1 ms | 99.98% | 46.2 MB | 23.00% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764230156/) | 135/135 | 5 ms | 52.00% | 46.2 MB | 35.54% |

</div>

## 小根堆只保存每条链的首个候选

把每条非空链表的表头、所属链编号和节点引用放入小根堆。取出堆顶节点后，如果其后还有节点，用后继直接替换堆顶，否则弹出。

### 手推一例

输入为 `lists = [[1,6],[],[1,4],[2,5]]`。

结果链表 `[1,1,2,4,5,6]`。

最初只有三个非空链表，候选值为 1、1、2。每取出一个最小节点，只需把它在原链上的下一个节点放回候选集合。空链表不占候选位置。

### 为什么成立

每条链中未处理的最小值一定在表头。堆顶因此等于所有尚未处理元素中的最小值。每条链最多贡献一个堆元素，操作规模由 k 决定。

时间复杂度为 `O(k + n log(k+1))`，辅助空间为 `O(k)`。

### 边界条件

值相同时元组需要可比较的第二关键字。使用链编号可以避免 Python 直接比较两个 ListNode 对象。

### 如何选解法

设总节点数为 N、非空链表数为 k。用最小堆时只需保留最多 k 个候选，随取随出。两两归并每轮重连链表，轮数至多为向上取整的 log₂ k。含大量空链时，初始化仍须检查所有表头。把节点一次收齐再排序还需要 O(N) 引用空间。

### Python 3 · 基础解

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

## Python 3 · 成对合并，逐轮将链表数减半

每轮合并两个升序链表，直接复用原有节点。每个节点在同一轮至多移动一次，经过至多向上取整的 log₂ k 轮只剩一条链。总节点数为 N，时间 O(k+N log(k+1))。复制一次表头数组来保护调用方的数组槽位，辅助空间 O(k)，各节点的 next 会改变。

### Python 3 · 对照解

```python
class Solution:
    def mergeKLists(self, lists):
        if not lists:
            return None
        heads = lists.copy()
        stride = 1
        dummy = ListNode(0)
        while stride < len(heads):
            for i in range(0, len(heads) - stride, 2 * stride):
                a, b = heads[i], heads[i + stride]
                tail = dummy
                while a and b:
                    if a.val <= b.val:
                        tail.next = a
                        a = a.next
                    else:
                        tail.next = b
                        b = b.next
                    tail = tail.next
                tail.next = a or b
                heads[i] = dummy.next
            stride *= 2
        return heads[0]
```

## Python 3 · 收集原节点后按值稳定排序

沿各条链只走一遍，把节点本身放入数组，以 val 为键排序后重连。原链是有序段，内建排序能够利用这些已有的顺序。最后一个节点的 next 要显式置空，避免其旧后继造成回环。k 是链表条数，N 是节点总数，保守的最坏时间为 O(k+N log(N+1))，辅助空间 O(N)。与堆相比，数组保存更多引用，减少了 Python 层反复维护候选堆的操作。

### Python 3 · 第三解

```python
from operator import attrgetter


class Solution:
    def mergeKLists(self, lists):
        nodes = []
        for p in lists:
            while p:
                nodes.append(p)
                p = p.next
        if not nodes:
            return None
        nodes.sort(key=attrgetter("val"))
        tail = None
        for p in reversed(nodes):
            p.next = tail
            tail = p
        return tail
```

## C++ 与 Java 的实现细节

按 1、2、4 倍增两条链表的间距，逐轮原地归并，每个节点每轮只处理一次。N 个节点和 k 条链表的时间为 O(k+N log(k+1))，额外空间 O(1)。

### C++ · 基础解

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

## C++ · 用最小堆只保存各链表的当前表头

空表不入堆。每次摘出当前最小节点后，只把它的后继放回堆。任一链表的后续值都不小于表头，因此堆顶始终是下一个可以输出的节点。总节点数 N、链表数 k 时，时间 O(k+N log(k+1))，辅助空间 O(k)，不改写表头数组的槽位。

### C++ · 对照解

```cpp
class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        auto later = [](ListNode* a, ListNode* b) { return a->val > b->val; };
        priority_queue<ListNode*, vector<ListNode*>, decltype(later)> heads(later);
        for (auto h : lists)
            if (h) heads.push(h);
        ListNode dummy(0);
        ListNode* tail = &dummy;
        while (!heads.empty()) {
            auto p = heads.top();
            heads.pop();
            if (p->next) heads.push(p->next);
            tail->next = p;
            tail = p;
        }
        return dummy.next;
    }
};
```

## C++ · 按节点值分桶，随后串回原节点

题面把节点值限定在 −10000 到 10000。把每个节点从输入链中取下，接到同值桶的表头，最后按值从小到大接好各桶。只修改 next，保留所有节点的身份和数值。同值节点的相对次序可能改变。设 k 为输入链表数、N 为节点数、U 为值域宽度，时间 O(k+N+U)，辅助空间 O(U)。当节点总数很小或值域很大时，初始化整张表的成本可能高于直接归并。

### C++ · 第三解

```cpp
class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        ListNode* only = nullptr;
        int used = 0;
        for (auto p : lists)
            if (p) {
                only = p;
                ++used;
            }
        if (used < 2) return only;
        vector<ListNode*> head(20001, nullptr);
        int lo = 20000, hi = 0;
        for (auto p : lists)
            while (p) {
                int v = p->val + 10000;
                lo = min(lo, v);
                hi = max(hi, v);
                auto next = p->next;
                p->next = head[v];
                head[v] = p;
                p = next;
            }
        ListNode dummy(0);
        auto tail = &dummy;
        for (int v = lo; v <= hi; ++v) {
            if (!head[v]) continue;
            tail->next = head[v];
            while (tail->next)
                tail = tail->next;
        }
        return dummy.next;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 用优先队列逐步输出最小节点

队列中每条非空链表只保留当前头部。弹出最小项后，把同一链表的下一个节点加入队列，其余链表不变。总节点数为 N，时间 O(k+N log(k+1))，辅助空间 O(k)。复用输入节点，保留表头数组中的引用。

### Java · 对照解

```java
class Solution {
    public ListNode mergeKLists(ListNode[] lists) {
        PriorityQueue<ListNode> q = new PriorityQueue<>((a, b) -> Integer.compare(a.val, b.val));
        for (ListNode h : lists)
            if (h != null) q.add(h);
        ListNode sentinel = new ListNode(0), tail = sentinel;
        while (!q.isEmpty()) {
            ListNode p = q.remove();
            if (p.next != null) q.add(p.next);
            tail.next = p;
            tail = p;
        }
        return sentinel.next;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 4,681 组输入用于[专项测试](../check_nodes.py)。在 Hot 100 目录运行 `python3 -B check_nodes.py --only 23` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
