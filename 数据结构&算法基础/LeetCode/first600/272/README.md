# 272. 最接近的二叉搜索树值 II

困难 · 算法 · [原题](https://leetcode.cn/problems/closest-binary-search-tree-value-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../271/README.md) · [下一题](../273/README.md)

在二叉搜索树中取距离目标最近的 k 个节点值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0272.Closest%20Binary%20Search%20Tree%20Value%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用两个栈归并逐渐远离目标的前驱与后继

先沿目标搜索路径把小于等于目标和大于目标的节点分栈。每次比较栈顶，取较近的一项，再向同一侧推进一个中序前驱或后继。

### 为什么成立

两栈分别按从大到小和从小到大的次序产生目标两侧的值。每一侧到目标的距离都不减，因此归并前 k 次即可。

时间复杂度为 `O(h+k)`，辅助空间为 `O(h)，不计结果`。

### 边界条件

一侧耗尽后只能从另一侧取值。每个入栈节点要么已输出，要么留在高度受限的栈内。

### Python 3

```python
class Solution:
    def closestKValues(self, root, target, k):
        lo = []
        hi = []
        while root:
            if root.val <= target:
                lo.append(root)
                root = root.right
            else:
                hi.append(root)
                root = root.left
        ans = []
        for _ in range(k):
            take_low = not hi or (lo and target - lo[-1].val <= hi[-1].val - target)
            q = lo if take_low else hi
            node = q.pop()
            ans.append(node.val)
            node = node.left if take_low else node.right
            while node:
                q.append(node)
                node = node.right if take_low else node.left
        return ans
```

## C++ 与 Java 的实现细节

沿搜索路径分别维护不大于目标的前驱栈和更大的后继栈。比较两个栈顶，选近的一侧后只推进该侧迭代器。每个节点至多出栈一次，时间 O(h+k)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<int> closestKValues(TreeNode* root, double target, int k) {
        vector<TreeNode*> lo, hi;
        while (root) {
            if (root->val <= target) {
                lo.push_back(root);
                root = root->right;
            } else {
                hi.push_back(root);
                root = root->left;
            }
        }
        vector<int> out;
        while (k--) {
            bool low =
                hi.empty() || (!lo.empty() && target - lo.back()->val <= hi.back()->val - target);
            auto& st = low ? lo : hi;
            auto p = st.back();
            st.pop_back();
            out.push_back(p->val);
            p = low ? p->left : p->right;
            while (p) {
                st.push_back(p);
                p = low ? p->right : p->left;
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> closestKValues(TreeNode root, double target, int k) {
        Deque<TreeNode> lo = new ArrayDeque<>(), hi = new ArrayDeque<>();
        while (root != null) {
            if (root.val <= target) {
                lo.push(root);
                root = root.right;
            } else {
                hi.push(root);
                root = root.left;
            }
        }
        List<Integer> out = new ArrayList<>();
        while (k-- > 0) {
            boolean low =
                hi.isEmpty() || (!lo.isEmpty() && target - lo.peek().val <= hi.peek().val - target);
            var st = low ? lo : hi;
            var p = st.pop();
            out.add(p.val);
            p = low ? p.left : p.right;
            while (p != null) {
                st.push(p);
                p = low ? p.right : p.left;
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 525 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
