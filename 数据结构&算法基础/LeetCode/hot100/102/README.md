# 102. 二叉树的层序遍历

Hot 100 · 第 41 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-level-order-traversal/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../543/README.md) · [下一题](../108/README.md)

按深度从小到大逐层返回节点值，空树返回空列表。

**数据范围与要求**　树可为空，最多 2,000 个节点，节点值在 −1,000 到 1,000 之间。同一层从左到右输出，每一层占一行。

Python 3 本次推荐[对照解](alternative.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764025816/) | 35/35 | 0 ms | 100.00% | 19.9 MB | 13.96% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764026418/) | 35/35 | 0 ms | 100.00% | 19.7 MB | 86.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764165900/) | 35/35 | 1 ms | 49.36% | 16.6 MB | 77.98% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764186751/) | 35/35 | 0 ms | 100.00% | 16.1 MB | 99.49% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764165972/) | 35/35 | 1 ms | 99.98% | 46.1 MB | 50.78% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764228241/) | 35/35 | 2 ms | 40.52% | 46.3 MB | 5.65% |

</div>

## 入队新节点前固定本层宽度

用双端队列保存待访问节点。在每一轮开头读取一次队长，本轮只取出这么多个节点，按先左后右的顺序追加它们的孩子。

若第二层是 [8, 9]，8 只有右孩子 12，9 只有左孩子 13。取出 8 后，队列变为 [9, 12]。再取出 9 本层就结束，[12, 13] 留给下一轮。

### 手推一例

输入为 `root = [1,2,3,null,4,5]`。树按层列出，null 表示空位。

输出 `[[1],[2,3],[4,5]]`。

处理第二层之前，队列里恰好是 2 和 3。弹出它们时依次加入 4、5，但这一轮只处理开头记下的两个节点。下一轮才读出 4、5。

### 为什么成立

初始队列只有根。假设某轮开始队列包含本层全部节点，且顺序从左到右。先进先出保证孩子排在未处理的父节点后面，逐个父节点先左后右追加孩子，下一轮自然只剩下一层，顺序也正确。

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

w 是最大层宽，队列短暂混合相邻两层，大小至多为两层宽度之和。若把返回结果也计入，空间为 O(n)。用列表从头删除会反复搬移元素，宽树上代价明显。

### 边界条件

一边出队一边用当前队长判定本层结束会让两层混在一起。测试用深度优先分层作为对照，还覆盖 2,000 个节点的单链树。

### 如何选解法

层序队列在每层开始时固定本轮长度，这样下一层刚入队的节点不会提前输出。另一种做法是按根、左、右访问，把节点追加到对应深度的行。两者都需要 O(n) 输出空间，额外存储分别受最大层宽和树高影响。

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

### C++ · 基础解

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

## C++ · 按深度把先序遍历结果写入各行

栈里先放右孩子、再放左孩子。同一深度的节点因此总是从左往右到达，直接把值追加到对应行即可。时间 O(n)，不计返回值只需 O(h) 栈空间。树很宽时可少存一整层节点，细长树上按层遍历也很合适。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<int>> levelOrder(TreeNode* root) {
        vector<vector<int>> rows;
        if (!root) return rows;
        vector<pair<TreeNode*, size_t>> todo{{root, 0}};
        while (!todo.empty()) {
            auto [node, depth] = todo.back();
            todo.pop_back();
            if (rows.size() == depth) rows.emplace_back();
            rows[depth].push_back(node->val);
            if (node->right) todo.emplace_back(node->right, depth + 1);
            if (node->left) todo.emplace_back(node->left, depth + 1);
        }
        return rows;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 深度优先遍历，按所在深度追加节点值

用先序顺序访问节点，每次按深度把值追加到对应列表。左子树先于右子树，因此同深度的相对顺序与层序遍历一致。时间 O(n)，不计输出的辅助空间 O(h)，h 为树高。适合宽而浅的树。

### Java · 对照解

```java
class Solution {
    public List<List<Integer>> levelOrder(TreeNode root) {
        List<List<Integer>> result = new ArrayList<>();
        Deque<TreeNode> todo = new ArrayDeque<>();
        Deque<Integer> levels = new ArrayDeque<>();
        if (root != null) {
            todo.push(root);
            levels.push(0);
        }
        while (!todo.isEmpty()) {
            TreeNode node = todo.pop();
            int d = levels.pop();
            if (d == result.size()) result.add(new ArrayList<>());
            result.get(d).add(node.val);
            if (node.right != null) {
                todo.push(node.right);
                levels.push(d + 1);
            }
            if (node.left != null) {
                todo.push(node.left);
                levels.push(d + 1);
            }
        }
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 102` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
