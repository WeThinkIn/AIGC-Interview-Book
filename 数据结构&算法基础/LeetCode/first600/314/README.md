# 314. 二叉树的垂直遍历

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-vertical-order-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../313/README.md) · [下一题](../315/README.md)

按从左到右的列序输出二叉树，同列从上到下，同层同列从左到右。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0314.Binary%20Tree%20Vertical%20Order%20Traversal/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 广度优先按水平坐标收集节点

根节点列号为零，左右孩子的列号分别减一和加一。按广度优先且先左后右的顺序将值加入各列。

### 为什么成立

广搜天然按深度排序，同一层的父子展开保持水平访问次序。因此每列收到的元素已经满足题意，最后按列号输出。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(n)`。

### 边界条件

同一格的多个节点保持原有先后关系，不能按数值重排。

### Python 3

```python
from collections import defaultdict


class Solution:
    def verticalOrder(self, root):
        if not root:
            return []
        cols = defaultdict(list)
        q = [(root, 0)]
        for p, x in q:
            cols[x].append(p.val)
            if p.left:
                q.append((p.left, x - 1))
            if p.right:
                q.append((p.right, x + 1))
        return [cols[i] for i in range(min(cols), max(cols) + 1)]
```

## C++ 与 Java 的实现细节

层序遍历先左后右，同一行同一列的访问顺序无需再排序。队列携带列号，记录最左和最右列后顺序取出。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> verticalOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<pair<TreeNode*, int>> q;
        q.emplace(root, 0);
        unordered_map<int, vector<int>> cols;
        int l = 0, r = 0;
        while (!q.empty()) {
            auto [p, j] = q.front();
            q.pop();
            cols[j].push_back(p->val);
            l = min(l, j);
            r = max(r, j);
            if (p->left) q.emplace(p->left, j - 1);
            if (p->right) q.emplace(p->right, j + 1);
        }
        for (int i = l; i <= r; i++)
            out.push_back(move(cols[i]));
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> verticalOrder(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null) return out;
        Map<Integer, List<Integer>> cols = new HashMap<>();
        Deque<TreeNode> nodes = new ArrayDeque<>();
        Deque<Integer> ids = new ArrayDeque<>();
        int l = 0, r = 0;
        nodes.add(root);
        ids.add(0);
        while (!nodes.isEmpty()) {
            TreeNode p = nodes.remove();
            int j = ids.remove();
            cols.computeIfAbsent(j, x -> new ArrayList<>()).add(p.val);
            l = Math.min(l, j);
            r = Math.max(r, j);
            if (p.left != null) {
                nodes.add(p.left);
                ids.add(j - 1);
            }
            if (p.right != null) {
                nodes.add(p.right);
                ids.add(j + 1);
            }
        }
        for (int i = l; i <= r; i++)
            out.add(cols.get(i));
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
