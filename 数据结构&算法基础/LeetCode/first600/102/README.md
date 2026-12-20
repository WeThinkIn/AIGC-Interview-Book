# 102. 二叉树的层序遍历

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-level-order-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../101/README.md) · [下一题](../103/README.md)

按深度从小到大输出二叉树节点值，同一层从左到右排列。空树返回空列表。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764025816/) | 35/35 | 0 ms | 100.00% | 19.9 MB | 13.96% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764026418/) | 35/35 | 0 ms | 100.00% | 19.7 MB | 86.01% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764165900/) | 35/35 | 1 ms | 49.36% | 16.6 MB | 77.98% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764165972/) | 35/35 | 1 ms | 99.98% | 46.1 MB | 50.78% |

</div>

## 入队新节点前固定本层宽度

用双端队列保存待访问节点。在每一轮开头读取一次队长，本轮只取出这么多个节点，按先左后右的顺序追加它们的孩子。

若第二层是 [8, 9]，8 只有右孩子 12，9 只有左孩子 13。取出 8 后，队列变为 [9, 12]。再取出 9 本层就结束，[12, 13] 留给下一轮。

### 为什么成立

初始队列只有根。假设某轮开始队列包含本层全部节点，且顺序从左到右。先进先出保证孩子排在未处理的父节点后面，逐个父节点先左后右追加孩子，下一轮自然只剩下一层，顺序也正确。

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

w 是最大层宽，队列短暂混合相邻两层，大小至多为两层宽度之和。若把返回结果也计入，空间为 O(n)。用列表从头删除会反复搬移元素，宽树上代价明显。

### 边界条件

一边出队一边用当前队长判定本层结束会让两层混在一起。测试用深度优先分层作为对照，还覆盖 2,000 个节点的单链树。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def levelOrder(self, root):
        if root is None:
            return []
        result = []
        queue = deque([root])
        while queue:
            row = []
            for _ in range(len(queue)):
                node = queue.popleft()
                row.append(node.val)
                if node.left is not None:
                    queue.append(node.left)
                if node.right is not None:
                    queue.append(node.right)
            result.append(row)
        return result
```

## 当前层与下一层分别存放

对当前层做一次列表推导收集节点值，再按父节点顺序依次展开左、右孩子。每个孩子只进入下一层一次。总时间 O(n)，辅助空间 O(w)，其中 w 为最大层宽。

### Python 3 · 对照解

```python
class Solution:
    def levelOrder(self, root):
        layer = [root] if root else []
        result = []
        while layer:
            result.append([node.val for node in layer])
            layer = [child for node in layer for child in (node.left, node.right)
                     if child is not None]
        return result
```

## C++ 与 Java 的实现细节

每一层开始时固定队列长度，途中入队的孩子留给下一层。按该层节点数预分配结果空间，时间 O(n)，辅助空间 O(w)，w 为最大层宽。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> levelOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            int size = q.size();
            auto& row = out.emplace_back();
            row.reserve(size);
            while (size--) {
                auto node = q.front();
                q.pop();
                row.push_back(node->val);
                if (node->left) q.push(node->left);
                if (node->right) q.push(node->right);
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> levelOrder(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> queue = new ArrayDeque<>();
        queue.add(root);
        while (!queue.isEmpty()) {
            int size = queue.size();
            List<Integer> row = new ArrayList<>(size);
            while (size-- > 0) {
                TreeNode node = queue.remove();
                row.add(node.val);
                if (node.left != null)
                    queue.add(node.left);
                if (node.right != null)
                    queue.add(node.right);
            }
            out.add(row);
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
