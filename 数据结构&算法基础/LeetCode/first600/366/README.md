# 366. 寻找二叉树的叶子节点

中等 · 算法 · [原题](https://leetcode.cn/problems/find-leaves-of-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../365/README.md) · [下一题](../367/README.md)

反复收集并删除当前所有叶节点，返回每轮被收集的值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0366.Find%20Leaves%20of%20Binary%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按子树高度确定成为叶子的轮次

逆序处理父节点在前的遍历列表。空孩子轮次设为负一，节点轮次等于两个孩子较晚的轮次加一，按轮次分组。

### 为什么成立

一个节点直到两个孩子都被移除后才成为叶子。最晚的孩子决定了它能被收集的最早下一轮。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(n)`。

### 边界条件

无需真正删除节点。每组内部的顺序不影响收集轮次。

### Python 3

```python
class Solution:
    def findLeaves(self, root):
        if not root:
            return []
        q = [root]
        for p in q:
            if p.left:
                q.append(p.left)
            if p.right:
                q.append(p.right)
        rank = {}
        ans = []
        for p in reversed(q):
            h = max(rank.pop(p.left, -1), rank.pop(p.right, -1)) + 1
            if h == len(ans):
                ans.append([])
            ans[h].append(p.val)
            rank[p] = h
        return ans
```

## C++ 与 Java 的实现细节

节点被移除的轮次等于它到最远叶子的距离。按后序遍历返回高度，空节点返回负一，每个节点直接进入对应高度的组。时间 O(n)，辅助栈空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> findLeaves(TreeNode* root) {
        vector<vector<int>> out;
        auto dfs = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return -1;
            int a = self(self, p->left), b = self(self, p->right), i = max(a, b) + 1;
            if (out.size() == i) out.emplace_back();
            out[i].push_back(p->val);
            return i;
        };
        dfs(dfs, root);
        return out;
    }
};
```

### Java

```java
class Solution {
    private int dfs(TreeNode p, List<List<Integer>> out) {
        if (p == null) return -1;
        int i = Math.max(dfs(p.left, out), dfs(p.right, out)) + 1;
        if (out.size() == i) out.add(new ArrayList<>());
        out.get(i).add(p.val);
        return i;
    }
    public List<List<Integer>> findLeaves(TreeNode root) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(root, out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
