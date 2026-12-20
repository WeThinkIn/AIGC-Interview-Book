# 138. 随机链表的复制

中等 · 算法 · [原题](https://leetcode.cn/problems/copy-list-with-random-pointer/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../137/README.md) · [下一题](../139/README.md)

深拷贝含有 next 和 random 两种引用的链表，新链表不得指回旧链表。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764028178/) | 19/19 | 55 ms | 43.57% | 19.9 MB | 28.10% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764032405/) | 19/19 | 57 ms | 30.29% | 19.8 MB | 81.54% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764172242/) | 19/19 | 9 ms | 37.04% | 14.5 MB | 99.70% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764172296/) | 19/19 | 0 ms | 100.00% | 46.1 MB | 5.53% |

</div>

## 把副本临时插在原节点之后

第一遍在每个原节点后插入它的副本。第二遍利用原节点的 random.next 直接得到随机目标的副本。第三遍把两条链表拆开，恢复每条原始边。

### 为什么成立

在全部副本创建之后，任一原节点 x 的副本都位于 x.next。这个对应关系在拆表前一直有效，因此自指、后向指针、多个节点指向同一目标都可以统一处理。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

空 random 要单独保留为空。若边创建副本边设置 random，指向后方的目标可能还没有副本。

### Python 3 · 基础解

```python
class Solution:
    def copyRandomList(self, head):
        cur = head
        while cur:
            copy = Node(cur.val)
            copy.next = cur.next
            cur.next = copy
            cur = copy.next
        cur = head
        while cur:
            if cur.random:
                cur.next.random = cur.random.next
            cur = cur.next.next
        first = head.next if head else None
        cur = head
        while cur:
            copy = cur.next
            cur.next = copy.next
            cur = cur.next
            copy.next = cur.next if cur else None
        return first
```

## 先创建全部副本，再查表连接

首轮为每个原节点创建新节点，以原节点为字典键。第二轮按映射同时填写 next 和 random。

每个原节点只有一个副本。通过映射恢复的两条边都指向新的节点，包含自环和向前指向的随机边。

时间为 期望 O(n)，辅助空间为 O(n)。提前记录 None 映射可统一处理空指针。原链表全程不被改写，代价是额外的字典。

### Python 3 · 对照解

```python
class Solution:
    def copyRandomList(self, head):
        copies = {None: None}
        node = head
        while node:
            copies[node] = Node(node.val)
            node = node.next
        node = head
        while node:
            replica = copies[node]
            replica.next = copies[node.next]
            replica.random = copies[node.random]
            node = node.next
        return copies[head]
```

## C++ 与 Java 的实现细节

把每个复制节点暂时插到原节点后面，随机指针目标的后继就是它的副本。拆链时恢复全部原指针。时间 O(n)，不计新链表的额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    Node* copyRandomList(Node* head) {
        for (Node* p = head; p != nullptr;) {
            Node* copy = new Node(p->val);
            copy->next = p->next;
            p->next = copy;
            p = copy->next;
        }
        for (Node* p = head; p != nullptr; p = p->next->next)
            if (p->random != nullptr) p->next->random = p->random->next;
        Node* result = head == nullptr ? nullptr : head->next;
        for (Node* p = head; p != nullptr;) {
            Node* copy = p->next;
            p->next = copy->next;
            copy->next = p->next == nullptr ? nullptr : p->next->next;
            p = p->next;
        }
        return result;
    }
};
```

### Java

```java
class Solution {
    public Node copyRandomList(Node head) {
        for (Node p = head; p != null;) {
            Node copy = new Node(p.val);
            copy.next = p.next;
            p.next = copy;
            p = copy.next;
        }
        for (Node p = head; p != null; p = p.next.next)
            if (p.random != null)
                p.next.random = p.random.next;
        Node result = head == null ? null : head.next;
        for (Node p = head; p != null;) {
            Node copy = p.next;
            p.next = copy.next;
            copy.next = p.next == null ? null : p.next.next;
            p = p.next;
        }
        return result;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
