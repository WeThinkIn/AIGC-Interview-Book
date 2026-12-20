# 515. 在每个树行中找最大值

中等 · 算法 · [原题](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../514/README.md) · [下一题](../516/README.md)

在二叉树每一层找出节点值的最大值。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/submissions/764053229/) | 78/78 | 1 ms | 54.18% | 20.6 MB | 73.41% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/submissions/764160943/) | 78/78 | 0 ms | 100.00% | 20.8 MB | 23.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按层展开并记录最大值

以列表保存同一层的节点，计算这一层的最大值，再顺次取出其非空孩子形成下一层。

### 为什么成立

从根所在的第零层开始，深度相同的所有节点恰好生成下一层的全部节点。每个节点只在其所在层参与一次最大值比较。

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

### 边界条件

空树返回空列表。层内可能全为负数，不能从零开始比较。w 表示最大层宽。

### Python 3 · 基础解

```python
class Solution:
    def largestValues(self, root):
        layer = [root] if root else []
        answer = []
        while layer:
            answer.append(max(node.val for node in layer))
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return answer
```

## 一次遍历同时取层最大值并收集孩子

当前层的首个值作为初始最大值，逐个比较的同时把非空孩子收集到下一层。

每个非根节点都只会由自己的父节点加入一次。每次循环处理同一深度的全部节点，比较结果就是该层最大值。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。全负数层不能用零初始化，空树返回空列表。

### Python 3 · 对照解

```python
class Solution:
    def largestValues(self, root):
        if not root:
            return []
        out = []
        level = [root]
        while level:
            best = level[0].val
            nxt = []
            for x in level:
                if x.val > best:
                    best = x.val
                if x.left:
                    nxt.append(x.left)
                if x.right:
                    nxt.append(x.right)
            out.append(best)
            level = nxt
        return out
```

## C++ 与 Java 的实现细节

每层开始时记录队列长度，只对这一批节点求最大值。使用最小整数初始化，以覆盖整层均为负数的情况。时间 O(n)，空间 O(最大层宽)。

### C++

```cpp
class Solution {
public:
    vector<int> largestValues(TreeNode* root) {
        vector<int> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            int k = q.size(), best = INT_MIN;
            while (k--) {
                auto p = q.front();
                q.pop();
                best = max(best, p->val);
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
            out.push_back(best);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> largestValues(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            int k = q.size(), best = Integer.MIN_VALUE;
            while (k-- > 0) {
                TreeNode p = q.remove();
                best = Math.max(best, p.val);
                if (p.left != null) q.add(p.left);
                if (p.right != null) q.add(p.right);
            }
            out.add(best);
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
