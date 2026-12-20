# 103. 二叉树的锯齿形层序遍历

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../102/README.md) · [下一题](../104/README.md)

按层返回节点值，相邻两层的读取方向相反。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/submissions/764036532/) | 33/33 | 1 ms | 8.53% | 19.3 MB | 49.04% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/submissions/764041417/) | 33/33 | 0 ms | 100.00% | 19.1 MB | 87.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐层收集，隔层翻转

维护从左到右的当前层。奇数深度翻转本层的值，再按原有节点顺序收集孩子。

### 为什么成立

每个父节点都先放左孩子，再放右孩子。父节点本身始终从左到右，因此下一层仍保持自然次序。

时间复杂度为 `O(n)`，辅助空间为 `O(w)，w 为最大层宽`。

### 边界条件

只翻转答案中的值。若把节点顺序也颠倒，下一层的子树顺序会错。

### Python 3 · 基础解

```python
class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, ans = [root], []
        while level:
            row = [node.val for node in level]
            if len(ans) & 1:
                row.reverse()
            ans.append(row)
            level = [
                child for node in level for child in (node.left, node.right) if child
            ]
        return ans
```

## 同步收集当前层与下一层

在同一轮循环写入节点值和下一层节点，收集孩子时始终先左后右，只在奇数层翻转本层输出。

父节点按从左到右的顺序访问，各自的左右孩子保持相同次序，下一层因此仍然有序。翻转值列表不会改变遍历次序。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。空树没有任何层。根在第零层，不用翻转。

### Python 3 · 对照解

```python
class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, result = [root], []
        while level:
            row, following = [], []
            for node in level:
                row.append(node.val)
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            if len(result) & 1:
                row.reverse()
            result.append(row)
            level = following
        return result
```

## C++ 与 Java 的实现细节

队列始终按从左到右的顺序处理，只根据层号奇偶改变输出下标。省去逐层翻转，时间 O(n)，额外空间 O(w)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> zigzagLevelOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        bool rev = false;
        while (!q.empty()) {
            int size = q.size();
            auto& row = out.emplace_back(size);
            for (int i = 0; i < size; i++) {
                auto p = q.front();
                q.pop();
                row[rev ? size - 1 - i : i] = p->val;
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
            rev = !rev;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> zigzagLevelOrder(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        if (root == null)
            return out;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        boolean rev = false;
        while (!q.isEmpty()) {
            int n = q.size();
            Integer[] row = new Integer[n];
            for (int i = 0; i < n; i++) {
                TreeNode p = q.remove();
                row[rev ? n - 1 - i : i] = p.val;
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
            out.add(Arrays.asList(row));
            rev = !rev;
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 3 + 101 组、对照解 通过 3 + 101 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
