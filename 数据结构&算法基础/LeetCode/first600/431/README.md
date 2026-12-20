# 431. 将 N 叉树编码为二叉树

困难 · 算法 · [原题](https://leetcode.cn/problems/encode-n-ary-tree-to-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../430/README.md) · [下一题](../432/README.md)

用一棵二叉树保存有序 N 叉树，并能在另一实例上解码。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0431.Encode%20N-ary%20Tree%20to%20Binary%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 左孩子右兄弟表示法

左指针存首个孩子，右指针把同一父节点的孩子按原次序串联。用显式栈逐个处理父节点。

### 为什么成立

每组孩子都由唯一的左边进入，再沿右边访问到末尾。两类指针职责固定，逆向扫描恰好恢复原列表。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

没有孩子时左指针为空。根节点没有兄弟，解码时只从左指针进入下一层。

### Python 3

```python
class Codec:
    def encode(self, root):
        if root is None:
            return None
        out = TreeNode(root.val)
        stack = [(root, out)]
        while stack:
            src, dst = stack.pop()
            prev = None
            for child in src.children or ():
                node = TreeNode(child.val)
                if prev is None:
                    dst.left = node
                else:
                    prev.right = node
                prev = node
                stack.append((child, node))
        return out

    def decode(self, data):
        if data is None:
            return None
        root = Node(data.val, [])
        stack = [(data, root)]
        while stack:
            src, dst = stack.pop()
            child = src.left
            while child:
                node = Node(child.val, [])
                dst.children.append(node)
                stack.append((child, node))
                child = child.right
        return root
```

## C++ 与 Java 的实现细节

二叉树的左指针指向第一个孩子，右指针串联同层兄弟。编码和解码都用原节点与新节点组成的队列迭代完成。每条孩子关系只处理一次，时间 O(n)，最坏空间 O(n)。

### C++

```cpp
class Codec {
public:
    TreeNode* encode(Node* root) {
        if (!root) return nullptr;
        auto out = new TreeNode(root->val);
        queue<pair<Node*, TreeNode*>> q;
        q.emplace(root, out);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            TreeNode** slot = &b->left;
            for (auto child : a->children) {
                *slot = new TreeNode(child->val);
                q.emplace(child, *slot);
                slot = &(*slot)->right;
            }
        }
        return out;
    }
    Node* decode(TreeNode* root) {
        if (!root) return nullptr;
        auto out = new Node(root->val);
        queue<pair<TreeNode*, Node*>> q;
        q.emplace(root, out);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            for (auto c = a->left; c; c = c->right) {
                auto child = new Node(c->val);
                b->children.push_back(child);
                q.emplace(c, child);
            }
        }
        return out;
    }
};
```

### Java

```java
class Codec {
    public TreeNode encode(Node root) {
        if (root == null) return null;
        TreeNode ans = new TreeNode(root.val);
        Deque<TreeNode> trees = new ArrayDeque<>();
        Deque<Node> nodes = new ArrayDeque<>();
        nodes.add(root);
        trees.add(ans);
        while (!nodes.isEmpty()) {
            Node a = nodes.remove();
            TreeNode b = trees.remove(), prev = null;
            if (a.children == null) continue;
            for (Node child : a.children) {
                TreeNode next = new TreeNode(child.val);
                if (prev == null)
                    b.left = next;
                else
                    prev.right = next;
                prev = next;
                nodes.add(child);
                trees.add(next);
            }
        }
        return ans;
    }
    public Node decode(TreeNode root) {
        if (root == null) return null;
        Node out = new Node(root.val, new ArrayList<>());
        Deque<TreeNode> trees = new ArrayDeque<>();
        Deque<Node> nodes = new ArrayDeque<>();
        trees.add(root);
        nodes.add(out);
        while (!trees.isEmpty()) {
            TreeNode a = trees.remove();
            Node b = nodes.remove();
            for (TreeNode c = a.left; c != null; c = c.right) {
                Node child = new Node(c.val, new ArrayList<>());
                b.children.add(child);
                trees.add(c);
                nodes.add(child);
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 6 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
