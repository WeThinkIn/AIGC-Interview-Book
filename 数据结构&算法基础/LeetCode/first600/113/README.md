# 113. 路径总和 II

中等 · 算法 · [原题](https://leetcode.cn/problems/path-sum-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../112/README.md) · [下一题](../114/README.md)

找出所有从根到叶且节点值总和等于目标值的路径。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/path-sum-ii/submissions/764036966/) | 115/115 | 1 ms | 51.84% | 19.7 MB | 99.95% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/path-sum-ii/submissions/764144974/) | 115/115 | 1 ms | 52.57% | 19.8 MB | 92.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用退出标记复用一条从根到当前点的路径

用显式栈记录待访问节点和剩余目标。进入节点时追加路径，并在孩子之前压入一个退出标记。处理标记时弹出路径尾部，仅在叶子恰好达标时复制当前路径。

### 为什么成立

深度优先遍历中，节点的退出标记必定在其全部孩子访问后出现。因此路径列表始终和正在访问的祖先链一致，每个叶子恰好检查一次。L 为所有输出路径的总长度。

时间复杂度为 `O(n+L)`，辅助空间为 `O(h)`。

### 边界条件

节点值可能为负，剩余目标变为负数时不能剪枝。达到和要求但仍有孩子的节点也不能结束路径。

### Python 3 · 基础解

```python
class Solution:
    def pathSum(self, root, target):
        if not root:
            return []
        result, path = [], []
        todo = [(root, target)]
        while todo:
            node, left = todo.pop()
            if node is None:
                path.pop()
                continue
            path.append(node.val)
            left -= node.val
            todo.append((None, 0))
            if not node.left and not node.right and left == 0:
                result.append(path.copy())
            if node.right:
                todo.append((node.right, left))
            if node.left:
                todo.append((node.left, left))
        return result
```

## 用待访问节点的深度恢复公共路径

显式栈保存节点、剩余目标和深度。访问下一节点前按深度截断上一条路径，保留共同的祖先。

按先左后右的深度优先顺序，出栈的新节点的祖先恰好是当前路径中长度等于它深度的前缀。残余目标为零且当前是叶子才记录完整路径。

时间为 O(n+L)，L 为输出元素总数，辅助空间为 O(h)，不含输出。每个入栈的路径元素只会被删去一次。输出要复制路径，避免后面的截断改动既有答案。

### Python 3 · 对照解

```python
class Solution:
    def pathSum(self, root, targetSum):
        if not root:
            return []
        out = []
        path = []
        stack = [(root, targetSum, 0)]
        while stack:
            node, left, depth = stack.pop()
            del path[depth:]
            path.append(node.val)
            remaining = left - node.val
            if not node.left and not node.right:
                if not remaining:
                    out.append(path.copy())
            else:
                if node.right:
                    stack.append((node.right, remaining, depth + 1))
                if node.left:
                    stack.append((node.left, remaining, depth + 1))
        return out
```

## C++ 与 Java 的实现细节

共用一条路径缓冲，进入节点压入键值，离开时弹出。只在满足目标的叶子复制路径，负数节点不影响判断。时间 O(n+结果总长)，空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> pathSum(TreeNode* root, int targetSum) {
        vector<vector<int>> out;
        vector<int> path;
        auto visit = [&](auto&& self, TreeNode* p, int left) -> void {
            if (!p) return;
            left -= p->val;
            path.push_back(p->val);
            if (!p->left && !p->right) {
                if (left == 0) out.push_back(path);
            } else {
                self(self, p->left, left);
                self(self, p->right, left);
            }
            path.pop_back();
        };
        visit(visit, root, targetSum);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(TreeNode p, int left, List<Integer> path, List<List<Integer>> out) {
        if (p == null)
            return;
        left -= p.val;
        path.add(p.val);
        if (p.left == null && p.right == null) {
            if (left == 0)
                out.add(new ArrayList<>(path));
        } else {
            dfs(p.left, left, path, out);
            dfs(p.right, left, path, out);
        }
        path.remove(path.size() - 1);
    }
    public List<List<Integer>> pathSum(TreeNode root, int targetSum) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(root, targetSum, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

基础解 通过 3 + 70 组、对照解 通过 3 + 70 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
