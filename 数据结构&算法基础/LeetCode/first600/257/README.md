# 257. 二叉树的所有路径

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-paths/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../256/README.md) · [下一题](../258/README.md)

返回从根节点到每个叶节点的完整路径，节点值之间用箭头连接。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-paths/submissions/764043181/) | 209/209 | 0 ms | 100.00% | 19.3 MB | 34.65% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 回溯共享根到当前节点的路径

访问节点时把值加入路径，遇到叶子才把各段拼成字符串。离开节点前弹出自身，供兄弟子树复用已有前缀。

### 为什么成立

进入任一节点前，路径里恰好保存它的所有祖先。加入该节点后若它是叶子，当前路径就是一个完整答案，每个叶子只访问一次。

时间复杂度为 `O(n+L)，L 为所有输出字符串的总长度`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

只有一个孩子的节点仍要继续走。回溯后应恢复路径，避免相邻分支相互污染。

### Python 3

```python
class Solution:
    def binaryTreePaths(self, root):
        result, path = [], []

        def visit(node):
            if node is None:
                return
            path.append(str(node.val))
            if not node.left and not node.right:
                result.append("->".join(path))
            else:
                visit(node.left)
                visit(node.right)
            path.pop()

        visit(root)
        return result
```

## C++ 与 Java 的实现细节

进入节点记录路径原长度，写入当前值，叶节点才复制完整字符串。回溯时截断到旧长度，兄弟分支复用同一缓冲区。时间 O(n+输出总长)，辅助空间 O(h)，按节点值长度有界计。

### C++

```cpp
class Solution {
public:
    vector<string> binaryTreePaths(TreeNode* root) {
        vector<string> out;
        string path;
        auto dfs = [&](auto&& self, TreeNode* p) -> void {
            if (!p) return;
            int len = path.size();
            if (len) path += "->";
            path += to_string(p->val);
            if (!p->left && !p->right)
                out.push_back(path);
            else {
                self(self, p->left);
                self(self, p->right);
            }
            path.resize(len);
        };
        dfs(dfs, root);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(TreeNode p, StringBuilder path, List<String> out) {
        if (p == null) return;
        int len = path.length();
        if (len != 0) path.append("->");
        path.append(p.val);
        if (p.left == null && p.right == null)
            out.add(path.toString());
        else {
            dfs(p.left, path, out);
            dfs(p.right, path, out);
        }
        path.setLength(len);
    }
    public List<String> binaryTreePaths(TreeNode root) {
        List<String> out = new ArrayList<>();
        dfs(root, new StringBuilder(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
