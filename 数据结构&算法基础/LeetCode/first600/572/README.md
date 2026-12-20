# 572. 另一棵树的子树

简单 · 算法 · [原题](https://leetcode.cn/problems/subtree-of-another-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../571/README.md) · [下一题](../573/README.md)

判断一棵二叉树中是否有与另一棵完全相同的子树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/subtree-of-another-tree/submissions/764148298/) | 185/185 | 4 ms | 97.82% | 19.4 MB | 58.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 带空节点标记的先序流与 KMP 匹配

把目标树先序遍历为包含空标记的序列，预处理前缀匹配长度。主树边遍历边进行 KMP 匹配。

### 为什么成立

补齐每个空孩子后，先序结果可以唯一还原树，且一个非空节点开始的完整子树恰好占一段连续序列。完整匹配不可能在子树内部提前结束。

时间复杂度为 `O(n+m)`，辅助空间为 `O(m+h)，m 为目标树大小，h 为主树高度`。

### 边界条件

用独立标记区分空节点与数字，避免单孩子方向或多位数边界造成误匹配。

### Python 3

```python
class Solution:
    def isSubtree(self, root, subRoot):
        def tokens(node):
            stack = [node]
            while stack:
                p = stack.pop()
                if p is None:
                    yield None
                else:
                    yield p.val
                    stack.append(p.right)
                    stack.append(p.left)

        pattern = list(tokens(subRoot))
        failure = [0] * len(pattern)
        j = 0
        for i in range(1, len(pattern)):
            while j and pattern[i] != pattern[j]:
                j = failure[j - 1]
            if pattern[i] == pattern[j]:
                j += 1
            failure[i] = j
        j = 0
        for value in tokens(root):
            while j and value != pattern[j]:
                j = failure[j - 1]
            if value == pattern[j]:
                j += 1
                if j == len(pattern):
                    return True
        return False
```

## C++ 与 Java 的实现细节

把小树前序编码成整数序列，空孩子也写入独立标记。大树用显式栈逐节点产生同样的序列，边遍历边做 KMP 匹配，避免保存整棵大树的序列。时间 O(n+m)，辅助空间 O(m+h)，h 是大树高度。

### C++

```cpp
class Solution {
public:
    bool isSubtree(TreeNode* root, TreeNode* subRoot) {
        if (!subRoot) return true;
        vector<int> pat;
        vector<TreeNode*> st{subRoot};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            pat.push_back(p ? p->val : INT_MIN);
            if (p) {
                st.push_back(p->right);
                st.push_back(p->left);
            }
        }
        vector<int> pi(pat.size());
        for (int i = 1, j = 0; i < pat.size(); i++) {
            while (j && pat[i] != pat[j])
                j = pi[j - 1];
            if (pat[i] == pat[j]) j++;
            pi[i] = j;
        }
        st.push_back(root);
        int j = 0;
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            int v = p ? p->val : INT_MIN;
            while (j && v != pat[j])
                j = pi[j - 1];
            if (v == pat[j] && ++j == pat.size()) return true;
            if (p) {
                st.push_back(p->right);
                st.push_back(p->left);
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean isSubtree(TreeNode root, TreeNode subRoot) {
        if (subRoot == null) return true;
        List<Integer> pat = new ArrayList<>();
        List<TreeNode> st = new ArrayList<>();
        st.add(subRoot);
        while (!st.isEmpty()) {
            TreeNode p = st.remove(st.size() - 1);
            pat.add(p == null ? Integer.MIN_VALUE : p.val);
            if (p != null) {
                st.add(p.right);
                st.add(p.left);
            }
        }
        int[] pi = new int[pat.size()];
        for (int i = 1, j = 0; i < pat.size(); i++) {
            int v = pat.get(i);
            while (j > 0 && v != pat.get(j))
                j = pi[j - 1];
            if (v == pat.get(j)) j++;
            pi[i] = j;
        }
        st.add(root);
        int j = 0;
        while (!st.isEmpty()) {
            TreeNode p = st.remove(st.size() - 1);
            int v = p == null ? Integer.MIN_VALUE : p.val;
            while (j > 0 && v != pat.get(j))
                j = pi[j - 1];
            if (v == pat.get(j) && ++j == pat.size()) return true;
            if (p != null) {
                st.add(p.right);
                st.add(p.left);
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
