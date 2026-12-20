# 513. 找树左下角的值

中等 · 算法 · [原题](https://leetcode.cn/problems/find-bottom-left-tree-value/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../512/README.md) · [下一题](../514/README.md)

找出非空二叉树最深一层最左端的节点值。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-bottom-left-tree-value/submissions/764053120/) | 79/79 | 1 ms | 61.43% | 22 MB | 92.31% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/find-bottom-left-tree-value/submissions/764160867/) | 79/79 | 2 ms | 55.56% | 22 MB | 91.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先右后左入队，最后访问树底最左节点

从根开始做广度优先搜索，每个父节点先加入右孩子，再加入左孩子。队列为空时返回最后取出的节点值。

### 为什么成立

按深度分层的先后次序不变，同层节点按从右到左排列。最后访问的节点恰好是最深一层的最左节点。

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

### 边界条件

根节点可能只有一个孩子。判断孩子是否存在应依据节点引用，节点值可能为零。w 表示最大层宽。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def findBottomLeftValue(self, root):
        q = deque([root])
        while q:
            node = q.popleft()
            if node.right:
                q.append(node.right)
            if node.left:
                q.append(node.left)
        return node.val
```

## 左到右展开整层，保留最后一层首项

逐层生成下一层列表，同一父节点先放左孩子再放右孩子。若不能生成下一层，就返回当前列表的首项。

按照父节点从左到右的顺序加入孩子可保持整层从左到右有序。最后一个非空层的首项就是树底最左节点。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。树只有根时第一次尝试展开就结束。

### Python 3 · 对照解

```python
class Solution:
    def findBottomLeftValue(self, root):
        level = [root]
        while True:
            nxt = []
            for p in level:
                if p.left:
                    nxt.append(p.left)
                if p.right:
                    nxt.append(p.right)
            if not nxt:
                return level[0].val
            level = nxt
```

## C++ 与 Java 的实现细节

层序遍历时先把右孩子入队，再放左孩子。每层最后处理最左节点，因此全树最后出队的节点就是最深层最左节点。时间 O(n)，空间 O(最大层宽)。

### C++

```cpp
class Solution {
public:
    int findBottomLeftValue(TreeNode* root) {
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            root = q.front();
            q.pop();
            if (root->right) q.push(root->right);
            if (root->left) q.push(root->left);
        }
        return root->val;
    }
};
```

### Java

```java
class Solution {
    public int findBottomLeftValue(TreeNode root) {
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        while (!q.isEmpty()) {
            root = q.remove();
            if (root.right != null) q.add(root.right);
            if (root.left != null) q.add(root.left);
        }
        return root.val;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
