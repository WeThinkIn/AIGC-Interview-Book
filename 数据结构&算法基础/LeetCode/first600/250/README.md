# 250. 统计同值子树

中等 · 算法 · [原题](https://leetcode.cn/problems/count-univalue-subtrees/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../249/README.md) · [下一题](../251/README.md)

统计所有节点的值都相同的二叉子树数量。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0250.Count%20Univalue%20Subtrees/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 由孩子的同值状态判断整棵子树

先按父节点先于孩子的顺序收集节点，再逆序遍历，保存已经判为同值的子树根。

### 为什么成立

一棵树同值，当且仅当每个非空孩子的子树都同值，且孩子根值等于当前值。逆序保证所有孩子先完成判断。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(n)`。

### 边界条件

叶子没有不符合条件的孩子，必然计数。空树返回零。

### Python 3

```python
class Solution:
    def countUnivalSubtrees(self, root):
        if not root:
            return 0
        q = [root]
        for u in q:
            if u.left:
                q.append(u.left)
            if u.right:
                q.append(u.right)
        same = set()
        ans = 0
        for u in reversed(q):
            if all(not v or (v in same and v.val == u.val) for v in (u.left, u.right)):
                same.add(u)
                ans += 1
        return ans
```

## C++ 与 Java 的实现细节

后序遍历返回子树是否所有值都相同。左右两棵子树都必须先访问，避免短路漏掉另一边独立成立的子树。时间 O(n)，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    int countUnivalSubtrees(TreeNode* root) {
        int count = 0;
        auto test = [&](auto&& self, TreeNode* p) -> bool {
            if (!p) return true;
            bool a = self(self, p->left), b = self(self, p->right);
            if (!a || !b || (p->left && p->left->val != p->val) ||
                (p->right && p->right->val != p->val))
                return false;
            count++;
            return true;
        };
        test(test, root);
        return count;
    }
};
```

### Java

```java
class Solution {
    private boolean test(TreeNode p, int[] count) {
        if (p == null) return true;
        boolean a = test(p.left, count), b = test(p.right, count);
        if (!a || !b || (p.left != null && p.left.val != p.val)
            || (p.right != null && p.right.val != p.val))
            return false;
        count[0]++;
        return true;
    }
    public int countUnivalSubtrees(TreeNode root) {
        int[] count = {0};
        test(root, count);
        return count[0];
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
