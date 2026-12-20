# 109. 有序链表转换二叉搜索树

中等 · 算法 · [原题](https://leetcode.cn/problems/convert-sorted-list-to-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../108/README.md) · [下一题](../110/README.md)

将升序链表转为高度平衡的二叉搜索树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/convert-sorted-list-to-binary-search-tree/submissions/764036710/) | 32/32 | 5 ms | 83.54% | 23.5 MB | 66.77% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按中序顺序消费链表

先统计长度，递归时给左子树分配一半节点。左子树建好后链表指针正好到达根，再向右移动并建右子树。

### 为什么成立

每次取出的链表值在中序序列中恰好排在左子树之后，因而中序有序。两边节点数最多相差一，等分下去得到高度平衡的树。

时间复杂度为 `O(n)`，辅助空间为 `O(log n)，不计输出树`。

### 边界条件

递归共享同一个表头游标。反复从表头寻找中点会多走很多步。

### Python 3

```python
class Solution:
    def sortedListToBST(self, head):
        cur, length = head, 0
        while cur:
            length += 1
            cur = cur.next

        def build(size):
            nonlocal head
            if not size:
                return None
            half = size // 2
            left = build(half)
            node = TreeNode(head.val)
            head = head.next
            node.left = left
            node.right = build(size - half - 1)
            return node

        return build(length)
```

## C++ 与 Java 的实现细节

先按链长分配平衡树两侧的节点数，按中序建树，每创建一个根节点就将链表游标推进一次。时间 O(n)，递归空间 O(log n)。

### C++

```cpp
class Solution {
    TreeNode* build(ListNode*& p, int n) {
        if (!n) return nullptr;
        auto left = build(p, n / 2);
        auto node = new TreeNode(p->val);
        p = p->next;
        node->left = left;
        node->right = build(p, n - 1 - n / 2);
        return node;
    }

public:
    TreeNode* sortedListToBST(ListNode* head) {
        int n = 0;
        for (auto p = head; p; p = p->next) n++;
        return build(head, n);
    }
};
```

### Java

```java
class Solution {
    private TreeNode build(ListNode[] p, int size) {
        if (size == 0)
            return null;
        TreeNode left = build(p, size / 2);
        TreeNode root = new TreeNode(p[0].val);
        p[0] = p[0].next;
        root.left = left;
        root.right = build(p, size - 1 - size / 2);
        return root;
    }
    public TreeNode sortedListToBST(ListNode head) {
        int n = 0;
        for (ListNode p = head; p != null; p = p.next) n++;
        return build(new ListNode[] {head}, n);
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
