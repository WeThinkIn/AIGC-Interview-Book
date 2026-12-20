# 173. 二叉搜索树迭代器

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-search-tree-iterator/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../172/README.md) · [下一题](../174/README.md)

实现按从小到大的顺序读取二叉搜索树节点的迭代器。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-search-tree-iterator/submissions/764039086/) | 61/61 | 5 ms | 76.13% | 25.2 MB | 42.96% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用栈按需展开左侧路径

初始把根到最左节点的路径压栈。每次取出栈顶后，把它右子树到最左节点的路径压栈。

### 为什么成立

栈顶总是中序遍历中第一个尚未返回的节点。每个节点只进栈和出栈各一次，连续调用的总耗时与访问节点数和树高之和成正比。

时间复杂度为 `初始化 O(h)，取下一个摊还 O(1)`，辅助空间为 `O(h)`。

### 边界条件

hasNext 只检查栈是否非空，不能提前弹出元素。单次 next 可能沿一条长链向下走，常数时间指摊还开销。

### Python 3

```python
class BSTIterator:
    def __init__(self, root):
        self.stack = []
        self.push_left(root)

    def push_left(self, node):
        while node:
            self.stack.append(node)
            node = node.left

    def next(self):
        node = self.stack.pop()
        self.push_left(node.right)
        return node.val

    def hasNext(self):
        return bool(self.stack)
```

## C++ 与 Java 的实现细节

栈顶始终是下一个尚未访问的中序节点。弹出后只需压入其右子树的左侧路径。每个节点进出栈一次，next 均摊 O(1)，空间 O(h)。

### C++

```cpp
class BSTIterator {
    vector<TreeNode*> path;
    void descend(TreeNode* p) {
        while (p) {
            path.push_back(p);
            p = p->left;
        }
    }

public:
    BSTIterator(TreeNode* root) { descend(root); }
    int next() {
        auto p = path.back();
        path.pop_back();
        descend(p->right);
        return p->val;
    }
    bool hasNext() { return !path.empty(); }
};
```

### Java

```java
class BSTIterator {
    private final Deque<TreeNode> path = new ArrayDeque<>();
    private void descend(TreeNode p) {
        while (p != null) {
            path.push(p);
            p = p.left;
        }
    }
    public BSTIterator(TreeNode root) {
        descend(root);
    }
    public int next() {
        TreeNode p = path.pop();
        descend(p.right);
        return p.val;
    }
    public boolean hasNext() {
        return !path.isEmpty();
    }
}
```

## 本地复核

Python 3 通过 1 + 90 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
