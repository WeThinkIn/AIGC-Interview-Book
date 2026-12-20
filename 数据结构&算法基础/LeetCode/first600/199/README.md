# 199. 二叉树的右视图

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-right-side-view/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../198/README.md) · [下一题](../200/README.md)

从右侧观察二叉树，按深度返回每层最靠右的一个节点值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764028780/) | 217/217 | 0 ms | 100.00% | 18.9 MB | 99.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每层保留右侧优先遍历时的第一个节点

栈中先压左孩子再压右孩子，保证右孩子先被弹出。若当前深度等于已保存的层数，说明第一次来到这一层，把节点值加入结果。

### 为什么成立

在相同深度上，右侧优先的深度遍历会先访问路径上第一个分歧处选择右分支的节点，因此首个访问节点正是这一层的最右节点。

时间复杂度为 `O(n)`，辅助空间为 `O(h) 不含输出`。

### 边界条件

不能只沿根的右孩子走到底。较深一层可能只有左子树里还有节点。

### Python 3

```python
class Solution:
    def rightSideView(self, root):
        stack = [(root, 0)] if root else []
        result = []
        while stack:
            node, d = stack.pop()
            if len(result) == d:
                result.append(node.val)
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return result
```

## C++ 与 Java 的实现细节

从左到右逐层入队，每层开始时队尾即为最右节点。要等整层处理完才读取下一次队尾。时间 O(n)，空间 O(w)，w 为最大层宽。

### C++

```cpp
class Solution {
public:
    vector<int> rightSideView(TreeNode* root) {
        vector<int> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            out.push_back(q.back()->val);
            for (int size = q.size(); size; size--) {
                auto p = q.front();
                q.pop();
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> rightSideView(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            out.add(q.getLast().val);
            for (int size = q.size(); size > 0; size--) {
                TreeNode p = q.remove();
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 + 45 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
