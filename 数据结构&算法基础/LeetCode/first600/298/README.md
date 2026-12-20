# 298. 二叉树最长连续序列

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-longest-consecutive-sequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../297/README.md) · [下一题](../299/README.md)

找出二叉树中只能从父亲走向孩子、每次恰好增加一的最长路径长度。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0298.Binary%20Tree%20Longest%20Consecutive%20Sequence/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 沿父子边传递连续递增长度

栈内保存以当前节点结尾的递增链长度。子节点比父节点恰好多一时延长，否则从该子节点重新计数。

### 为什么成立

每个非根节点只有一个父亲，以它结尾的合法长链只能接在父亲的链后。取所有结尾的最大长度即覆盖所有可能路径。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

不能把左右分支拼接，也不能把相差一但递减的边算入。

### Python 3

```python
class Solution:
    def longestConsecutive(self, root):
        if not root:
            return 0
        best = 1
        q = [(root, 1)]
        while q:
            u, k = q.pop()
            best = max(best, k)
            for v in (u.left, u.right):
                if v:
                    q.append((v, k + 1 if v.val == u.val + 1 else 1))
        return best
```

## C++ 与 Java 的实现细节

从根向下遍历，栈中保留以当前节点结尾的连续长度。只有孩子恰好比父亲大一时才延长，否则从孩子重新计数。时间 O(n)，显式栈 O(h)。

### C++

```cpp
class Solution {
public:
    int longestConsecutive(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, int>> st{{root, 1}};
        int ans = 0;
        while (!st.empty()) {
            auto [p, len] = st.back();
            st.pop_back();
            ans = max(ans, len);
            for (auto child : {p->left, p->right})
                if (child)
                    st.emplace_back(child, (long long)child->val - p->val == 1 ? len + 1 : 1);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int longestConsecutive(TreeNode root) {
        if (root == null) return 0;
        Deque<TreeNode> nodes = new ArrayDeque<>();
        Deque<Integer> lens = new ArrayDeque<>();
        nodes.push(root);
        lens.push(1);
        int ans = 0;
        while (!nodes.isEmpty()) {
            TreeNode p = nodes.pop();
            int len = lens.pop();
            ans = Math.max(ans, len);
            if (p.left != null) {
                nodes.push(p.left);
                lens.push((long) p.left.val - p.val == 1 ? len + 1 : 1);
            }
            if (p.right != null) {
                nodes.push(p.right);
                lens.push((long) p.right.val - p.val == 1 ? len + 1 : 1);
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 150 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
