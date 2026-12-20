# 538. 把二叉搜索树转换为累加树

中等 · 算法 · [原题](https://leetcode.cn/problems/convert-bst-to-greater-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../537/README.md) · [下一题](../539/README.md)

把二叉搜索树中每个值替换为不小于它的所有原值之和。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/convert-bst-to-greater-tree/submissions/764054203/) | 215/215 | 4 ms | 31.78% | 20.8 MB | 86.44% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/convert-bst-to-greater-tree/submissions/764147594/) | 215/215 | 2 ms | 64.20% | 20.8 MB | 85.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按降序访问节点并累加

按右子树、根、左子树的顺序遍历，维护已经访问的原始值之和。在读出一个节点值并计入后，再覆盖节点。

### 为什么成立

严格二叉搜索树的逆中序顺序递减。刚计入当前值时，前缀和所覆盖的恰好是所有不小于当前值的节点。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

遍历只依赖原来的左右链接，所以覆盖节点值不会干扰后续访问。h 为树高。

### Python 3 · 基础解

```python
class Solution:
    def convertBST(self, root):
        node = root
        stack = []
        total = 0
        while node or stack:
            while node:
                stack.append(node)
                node = node.right
            node = stack.pop()
            total += node.val
            node.val = total
            node = node.left
        return root
```

## 反向 Morris 遍历累加较大键

通过右子树最左侧节点的空左指针暂存返回路径。返回原节点时恢复指针，累加当前键，再向左走。

右、根、左的次序使所有比当前键大的值都先被计入。每个临时指针只建立和拆除一次，原树的结构最终恢复。

时间为 O(n)，辅助空间为 O(1)。没有右孩子时可立刻处理该节点。累加前须读取旧键，临时连接用节点身份判断。

### Python 3 · 对照解

```python
class Solution:
    def convertBST(self, root):
        node = root
        s = 0
        while node:
            if node.right:
                link = node.right
                while link.left and link.left is not node:
                    link = link.left
                if link.left is None:
                    link.left = node
                    node = node.right
                    continue
                link.left = None
            s += node.val
            node.val = s
            node = node.left
        return root
```

## C++ 与 Java 的实现细节

按右、根、左的顺序访问，累计值正好包含所有更大键与当前键。反向 Morris 遍历利用后继节点的空左指针，更新键值时恢复临时链接。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    TreeNode* convertBST(TreeNode* root) {
        TreeNode* cur = root;
        int total = 0;
        while (cur != nullptr) {
            if (cur->right != nullptr) {
                TreeNode* p = cur->right;
                while (p->left != nullptr && p->left != cur)
                    p = p->left;
                if (p->left == nullptr) {
                    p->left = cur;
                    cur = cur->right;
                    continue;
                }
                p->left = nullptr;
            }
            total += cur->val;
            cur->val = total;
            cur = cur->left;
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode convertBST(TreeNode root) {
        TreeNode cur = root;
        int total = 0;
        while (cur != null) {
            if (cur.right != null) {
                TreeNode p = cur.right;
                while (p.left != null && p.left != cur)
                    p = p.left;
                if (p.left == null) {
                    p.left = cur;
                    cur = cur.right;
                    continue;
                }
                p.left = null;
            }
            total += cur.val;
            cur.val = total;
            cur = cur.left;
        }
        return root;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
