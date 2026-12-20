# 237. 删除链表中的节点

中等 · 算法 · [原题](https://leetcode.cn/problems/delete-node-in-a-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../236/README.md) · [下一题](../238/README.md)

只给出单链表中一个非尾节点的引用，要求删除对应元素且保持其他值的顺序。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/delete-node-in-a-linked-list/submissions/764040065/) | 41/41 | 56 ms | 32.69% | 19.2 MB | 93.44% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/delete-node-in-a-linked-list/submissions/764145448/) | 41/41 | 52 ms | 62.28% | 19.3 MB | 57.86% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 覆盖当前值并跳过后继节点

把后继节点的值写入当前节点，再把当前节点的 next 指针改为后继的 next。

### 为什么成立

修改前缀无需知道前驱。改写后从表头看到的序列正好少了原目标值，原后继值及其后面的全部元素仍按原序出现。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

该办法改变的是链表可见的值序列，被物理移除的是后继对象。目标为尾节点时不能使用。

### Python 3 · 基础解

```python
class Solution:
    def deleteNode(self, node):
        node.val = node.next.val
        node.next = node.next.next
```

## 一次保存后继引用并同时更新值和指针

先保留后继引用，再把后继的值和下一指针写入当前节点。

前驱仍然指向当前对象，但这个位置现在表示后继的值。原后继被跳过，链长减一，其余节点的相对次序不变。

时间为 O(1)，辅助空间为 O(1)。题目按值序列检验删除，不能保证删除的是给定对象本身。尾节点没有后继，不满足这个方法的前提。

### Python 3 · 对照解

```python
class Solution:
    def deleteNode(self, node):
        after = node.next
        node.val, node.next = after.val, after.next
```

## C++ 与 Java 的实现细节

题面保证给定节点不是尾节点。把后继的值复制到当前位置，再跳过后继，保持可见值序列正确。外部若持有节点引用，要留意节点身份的变化。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    void deleteNode(ListNode* node) {
        node->val = node->next->val;
        node->next = node->next->next;
    }
};
```

### Java

```java
class Solution {
    public void deleteNode(ListNode node) {
        node.val = node.next.val;
        node.next = node.next.next;
    }
}
```

## 本地复核

基础解 通过 2 + 64 组、对照解 通过 2 + 64 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
