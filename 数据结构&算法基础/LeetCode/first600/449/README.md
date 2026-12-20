# 449. 序列化和反序列化二叉搜索树

中等 · 算法 · [原题](https://leetcode.cn/problems/serialize-and-deserialize-bst/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../448/README.md) · [下一题](../450/README.md)

把二叉搜索树编码为紧凑字符串，并据此恢复完全相同的树。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/serialize-and-deserialize-bst/submissions/764049955/) | 62/62 | 80 ms | 22.11% | 22.4 MB | 40.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/serialize-and-deserialize-bst/submissions/764147024/) | 62/62 | 67 ms | 91.30% | 22 MB | 77.17% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 利用搜索树有序性省去所有空节点标记

按先序遍历写出所有非空节点。重建时栈保存右子树尚未确定的祖先。新值小于栈顶时接到它的左边，否则连续弹出较小节点，接到最后弹出节点的右边。

### 为什么成立

先序遍历离开左子树后首次遇到更大的值，意味着进入某个祖先的右子树。连续弹出的最后一个较小值，正是这个祖先。每个节点至多入栈和出栈各一次。

时间复杂度为 `O(n)`，辅助空间为 `O(n) 含编解码缓冲`。

### 边界条件

这里依赖严格的二叉搜索树顺序。普通二叉树无法只靠一串先序值恢复形状，空树用空串表示。

### Python 3 · 基础解

```python
class Codec:
    def serialize(self, root):
        if not root:
            return ""
        stack = [root]
        data = []
        while stack:
            node = stack.pop()
            data.append(str(node.val))
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        return ",".join(data)

    def deserialize(self, data):
        if not data:
            return None
        values = map(int, data.split(","))
        root = TreeNode(next(values))
        path = [root]
        for value in values:
            child = TreeNode(value)
            if value < path[-1].val:
                path[-1].left = child
            else:
                while path and path[-1].val < value:
                    parent = path.pop()
                parent.right = child
            path.append(child)
        return root
```

## 暂存右分支并批量还原先序节点

沿左链读出先序，栈中只保留尚未访问的右子树。解码时预先构造全部节点，维护待连接右孩子的祖先栈。

先序的下一个较小键一定是刚访问节点的左孩子。遇到较大键时，连续弹出的祖先中最后一个正是尚未展开右子树且键小于新值的最高祖先。每个键只入栈和出栈至多一次。

时间为 O(n)，辅助空间为 O(n)。以空串表示空树。题设搜索树键互异，偏斜树也不需要递归。

### Python 3 · 对照解

```python
class Codec:
    def serialize(self, root):
        right = []
        values = []
        while root or right:
            if not root:
                root = right.pop()
            values.append(str(root.val))
            if root.right:
                right.append(root.right)
            root = root.left
        return " ".join(values)

    def deserialize(self, data):
        if not data:
            return None
        nodes = [TreeNode(int(v)) for v in data.split()]
        path = []
        for node in nodes:
            if path:
                if node.val < path[-1].val:
                    path[-1].left = node
                else:
                    parent = path.pop()
                    while path and path[-1].val < node.val:
                        parent = path.pop()
                    parent.right = node
            path.append(node)
        return nodes[0]
```

## C++ 与 Java 的实现细节

二叉搜索树的前序遍历在键互异时可以唯一还原原树。新键比栈顶小时接左孩子，否则不断弹出更小的祖先，接到最后弹出的节点右侧。无需空节点标记。按定长键计耗时 O(n)，路径栈 O(h)，字符串解析还需 O(n) 存储。

### C++

```cpp
class Codec {
public:
    string serialize(TreeNode* root) {
        if (!root) return "";
        vector<TreeNode*> st{root};
        string out;
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            out += to_string(p->val);
            out += ' ';
            if (p->right) st.push_back(p->right);
            if (p->left) st.push_back(p->left);
        }
        return out;
    }
    TreeNode* deserialize(string data) {
        istringstream input(data);
        int v;
        if (!(input >> v)) return nullptr;
        auto root = new TreeNode(v);
        vector<TreeNode*> st{root};
        while (input >> v) {
            auto cur = new TreeNode(v);
            TreeNode* parent = nullptr;
            while (!st.empty() && st.back()->val < v) {
                parent = st.back();
                st.pop_back();
            }
            if (parent)
                parent->right = cur;
            else
                st.back()->left = cur;
            st.push_back(cur);
        }
        return root;
    }
};
```

### Java

```java
public class Codec {
    public String serialize(TreeNode root) {
        if (root == null) return "";
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        StringBuilder out = new StringBuilder();
        while (!st.isEmpty()) {
            TreeNode p = st.pop();
            out.append(p.val).append(' ');
            if (p.right != null) st.push(p.right);
            if (p.left != null) st.push(p.left);
        }
        return out.toString();
    }
    public TreeNode deserialize(String data) {
        if (data.isEmpty()) return null;
        StringTokenizer in = new StringTokenizer(data);
        TreeNode root = new TreeNode(Integer.parseInt(in.nextToken()));
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        while (in.hasMoreTokens()) {
            TreeNode cur = new TreeNode(Integer.parseInt(in.nextToken())), parent = null;
            while (!st.isEmpty() && st.peek().val < cur.val)
                parent = st.pop();
            if (parent == null)
                st.peek().left = cur;
            else
                parent.right = cur;
            st.push(cur);
        }
        return root;
    }
}
```

## 本地复核

基础解 通过 2 + 46 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
