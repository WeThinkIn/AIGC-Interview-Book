# 430. 扁平化多级双向链表

中等 · 算法 · [原题](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../429/README.md) · [下一题](../431/README.md)

把含有子链的多级双向链表展开为单层链表，按子链优先的顺序排列。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/submissions/764049138/) | 26/26 | 52 ms | 50.68% | 19.7 MB | 71.23% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/submissions/764160120/) | 26/26 | 53 ms | 43.84% | 19.5 MB | 98.63% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用栈保存各层暂时跳过的后继

遇到子链先保存原后继，再将该节点连接到子链头。走到当前层末尾时从栈中取出最近一次保存的后继，继续连接。

### 为什么成立

栈顶总是当前最内层尚未访问的兄弟链，弹出顺序与深度优先遍历的返回顺序一致。每个节点只处理一次，h 是嵌套深度。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

重新连接时同时修复 prev 和 next，展开过的 child 需清空。空表直接返回。

### Python 3 · 基础解

```python
class Solution:
    def flatten(self, head):
        node = head
        pending = []
        while node:
            if node.child:
                if node.next:
                    pending.append(node.next)
                node.next = node.child
                node.child.prev = node
                node.child = None
            elif not node.next and pending:
                node.next = pending.pop()
                node.next.prev = node
            node = node.next
        return head
```

## 在遇到孩子时把整条同级链插入后继之前

遇到孩子后沿当前子链的同级后继找到尾部。把原后继接到这个尾部，再将孩子放到当前节点正后方，随后继续沿 next 走。

此时子链尚未展开，每条原有同级链只会为寻尾扫描一次。后续遇到更深的孩子会在保留的后继之前继续插入，正好生成深度优先顺序。

时间为 O(n)，辅助空间为 O(1)。插入两端都要修复反向链接。原后继可能为空，每次使用孩子后都把 child 清空。

### Python 3 · 对照解

```python
class Solution:
    def flatten(self, head):
        p = head
        while p:
            if p.child:
                child = p.child
                end = child
                while end.next:
                    end = end.next
                end.next = p.next
                if p.next:
                    p.next.prev = end
                p.next = child
                child.prev = p
                p.child = None
            p = p.next
        return head
```

## C++ 与 Java 的实现细节

发现子链表就把它接在当前节点和原后继之间，清空 child，并同时修复两侧的 prev。寻找子链尾时只扫描该层原始边，继续前进时才处理更深层，每条边被检查常数次。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    Node* flatten(Node* head) {
        for (Node* p = head; p != nullptr; p = p->next) {
            if (p->child == nullptr) continue;
            Node* first = p->child;
            Node* last = first;
            while (last->next != nullptr)
                last = last->next;
            last->next = p->next;
            if (p->next != nullptr) p->next->prev = last;
            first->prev = p;
            p->next = first;
            p->child = nullptr;
        }
        return head;
    }
};
```

### Java

```java
class Solution {
    public Node flatten(Node head) {
        for (Node p = head; p != null; p = p.next) {
            if (p.child == null) continue;
            Node first = p.child;
            Node last = first;
            while (last.next != null)
                last = last.next;
            last.next = p.next;
            if (p.next != null) p.next.prev = last;
            first.prev = p;
            p.next = first;
            p.child = null;
        }
        return head;
    }
}
```

## 本地复核

基础解 通过 3 + 90 组、对照解 通过 3 + 90 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
