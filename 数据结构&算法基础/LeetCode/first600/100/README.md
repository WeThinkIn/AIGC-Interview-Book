# 100. 相同的树

简单 · 算法 · [原题](https://leetcode.cn/problems/same-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../99/README.md) · [下一题](../101/README.md)

判断两棵二叉树的形状与对应节点值是否完全相同。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/same-tree/submissions/764036479/) | 68/68 | 0 ms | 100.00% | 19.2 MB | 33.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 将对应位置的节点成对压栈

从根节点对开始。引用相同则该子树相同。若只有一侧为空或节点值不同就返回假，否则把左右孩子分别配对压栈。

### 为什么成立

两棵非空树相同，等价于根值相等且两组对应子树都相同。显式栈反复应用这个条件，检查结束仍未发现差异即可返回真。h 表示树高。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

只有中序序列相同不能判定树形相同。一个左孩子和一个右孩子即使值一样，也属于不同结构。

### Python 3

```python
class Solution:
    def isSameTree(self, p, q) -> bool:
        stack = [(p, q)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            if a is None or b is None or a.val != b.val:
                return False
            stack.append((a.left, b.left))
            stack.append((a.right, b.right))
        return True
```

## C++ 与 Java 的实现细节

成对比较对应位置，遇到一空一非空或者数值不等时立即返回。最坏时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    bool isSameTree(TreeNode* p, TreeNode* q) {
        if (p == nullptr || q == nullptr) return p == q;
        return p->val == q->val && isSameTree(p->left, q->left) &&
               isSameTree(p->right, q->right);
    }
};
```

### Java

```java
class Solution {
    public boolean isSameTree(TreeNode p, TreeNode q) {
        if (p == null || q == null)
            return p == q;
        return p.val == q.val && isSameTree(p.left, q.left) && isSameTree(p.right, q.right);
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
