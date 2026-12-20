# 426. 将二叉搜索树转化为排序的双向链表

中等 · 算法 · [原题](https://leetcode.cn/problems/convert-binary-search-tree-to-sorted-doubly-linked-list/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../425/README.md) · [下一题](../427/README.md)

复用二叉搜索树节点，把左右孩子指针改成有序循环链表的前驱和后继。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0426.Convert%20Binary%20Search%20Tree%20to%20Sorted%20Doubly%20Linked%20List/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 中序遍历原地串接

中序弹出一个节点就把它接到上一个节点的右侧，最后再让表头和表尾互连。

### 为什么成立

中序顺序就是键的升序。覆盖前驱的右指针时，待访问路径已经由遍历栈和当前节点保存。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

空树返回空。单节点的两个方向都应指回自身。

### Python 3

```python
class Solution:
    def treeToDoublyList(self, root):
        if root is None:
            return None
        stack = []
        head = prev = None
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            node = stack.pop()
            if prev:
                prev.right = node
                node.left = prev
            else:
                head = node
            prev = node
            root = node.right
        prev.right = head
        head.left = prev
        return head
```

## C++ 与 Java 的实现细节

中序遍历时把前一个节点与当前节点双向相连。记录第一个节点，遍历结束再连接首尾，所有节点均为原树节点。时间 O(n)，显式栈 O(h)，会永久改写树形链接。

### C++

```cpp
class Solution {
public:
    Node* treeToDoublyList(Node* root) {
        if (!root) return nullptr;
        vector<Node*> st;
        Node* head = nullptr;
        Node* prev = nullptr;
        while (root || !st.empty()) {
            while (root) {
                st.push_back(root);
                root = root->left;
            }
            root = st.back();
            st.pop_back();
            if (!prev)
                head = root;
            else {
                prev->right = root;
                root->left = prev;
            }
            prev = root;
            root = root->right;
        }
        head->left = prev;
        prev->right = head;
        return head;
    }
};
```

### Java

```java
class Solution {
    public Node treeToDoublyList(Node root) {
        if (root == null) return null;
        Deque<Node> st = new ArrayDeque<>();
        Node head = null, prev = null;
        while (root != null || !st.isEmpty()) {
            while (root != null) {
                st.push(root);
                root = root.left;
            }
            root = st.pop();
            if (prev == null)
                head = root;
            else {
                prev.right = root;
                root.left = prev;
            }
            prev = root;
            root = root.right;
        }
        head.left = prev;
        prev.right = head;
        return head;
    }
}
```

## 本地复核

Python 3 通过 631 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
