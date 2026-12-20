# 107. 二叉树的层序遍历 II

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-level-order-traversal-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../106/README.md) · [下一题](../108/README.md)

自底向上返回二叉树各层，同一层从左到右。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal-ii/submissions/764036650/) | 34/34 | 0 ms | 100.00% | 19.3 MB | 48.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 层序遍历后翻转层次

按自然层序写入各行，最后一次性翻转外层列表。

### 为什么成立

父节点按从左到右展开，先左后右加入孩子就能保持行内顺序。翻转外层只改变层与层的位置。

时间复杂度为 `O(n)`，辅助空间为 `O(w)，w 为最大层宽`。

### 边界条件

空树返回空列表。每次往列表开头插入一行会增加移动开销。

### Python 3

```python
class Solution:
    def levelOrderBottom(self, root):
        if not root:
            return []
        ans, layer = [], [root]
        while layer:
            ans.append([p.val for p in layer])
            layer = [q for p in layer for q in (p.left, p.right) if q]
        ans.reverse()
        return ans
```

## C++ 与 Java 的实现细节

按层得到各行，再整体翻转外层容器。保留每行内部左右次序，同时避免反复在数组首部插入。时间 O(n)，不计输出空间 O(w)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> levelOrderBottom(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            auto& row = out.emplace_back();
            int size = q.size();
            row.reserve(size);
            while (size--) {
                auto p = q.front();
                q.pop();
                row.push_back(p->val);
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> levelOrderBottom(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            int size = q.size();
            List<Integer> row = new ArrayList<>(size);
            while (size-- > 0) {
                TreeNode p = q.remove();
                row.add(p.val);
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
            out.add(row);
        }
        Collections.reverse(out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 101 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
