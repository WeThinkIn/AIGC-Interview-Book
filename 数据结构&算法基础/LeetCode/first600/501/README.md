# 501. 二叉搜索树中的众数

简单 · 算法 · [原题](https://leetcode.cn/problems/find-mode-in-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../500/README.md) · [下一题](../502/README.md)

找出含重复键的二叉搜索树中所有出现次数最多的值。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-mode-in-binary-search-tree/submissions/764052630/) | 25/25 | 7 ms | 14.57% | 21.8 MB | 53.85% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/find-mode-in-binary-search-tree/submissions/764147391/) | 25/25 | 2 ms | 76.56% | 21.7 MB | 72.44% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两遍 Morris 中序扫描

以中序前驱的空右指针作为回到当前节点的临时路径，第二次遇见时恢复。第一遍统计最长同值段，第二遍只输出达到最大长度的段。

### 为什么成立

中序序列非递减，同值一定相邻。每次临时连接都恰好建立和移除一次，两次完整扫描后的树与原树一致。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

第一遍只保存最大次数，可以避免为后来会被淘汰的众数提前分配数组。遍历中途不能退出。

### Python 3 · 基础解

```python
class Solution:
    def findMode(self, root):
        def values():
            p = root
            while p:
                if p.left:
                    before = p.left
                    while before.right and before.right is not p:
                        before = before.right
                    if not before.right:
                        before.right = p
                        p = p.left
                        continue
                    before.right = None
                yield p.val
                p = p.right

        def counts():
            last, length = None, 0
            for value in values():
                if length and value != last:
                    yield last, length
                    length = 0
                last, length = value, length + 1
            if length:
                yield last, length

        best = max((n for _, n in counts()), default=0)
        return [v for v, n in counts() if n == best]
```

## 一次中序遍历维护连续段众数

借助显式栈按非降序读出节点。连续计数超过历史最大值时清空旧候选，恰好相等时追加。

相同键在中序序列中必定相邻。每一段只在计数首次达到当前峰值时追加一次。若后续超过峰值，旧值便不再是众数，可以整体替换。

时间为 O(n)，辅助空间为 O(h + n)，h 为树高，临时候选最多 n 个。若所有键互异，每个键都要输出。中途可能出现很多并列候选，即使最终只剩一个众数也需计算这部分内存。

### Python 3 · 对照解

```python
class Solution:
    def findMode(self, root):
        stack, result = [], []
        last = None
        longest = repeat = 0
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            x = root.val
            repeat = repeat + 1 if x == last else 1
            last = x
            if repeat > longest:
                result = [x]
                longest = repeat
            elif repeat == longest:
                result.append(x)
            root = root.right
        return result
```

## C++ 与 Java 的实现细节

二叉搜索树中序序列不降，相等值连续出现。Morris 遍历临时连接中序前驱并在回访时恢复，按连续次数维护众数集合。时间 O(n)，遍历指针 O(1)，候选缓冲区最坏 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> findMode(TreeNode* root) {
        vector<int> out;
        int prev = 0, run = 0, best = 0;
        while (root) {
            if (root->left) {
                auto p = root->left;
                while (p->right && p->right != root)
                    p = p->right;
                if (!p->right) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            run = root->val == prev ? run + 1 : 1;
            prev = root->val;
            if (run > best) {
                best = run;
                out.clear();
            }
            if (run == best) out.push_back(prev);
            root = root->right;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] findMode(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        int prev = 0, run = 0, best = 0;
        while (root != null) {
            if (root.left != null) {
                TreeNode p = root.left;
                while (p.right != null && p.right != root)
                    p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                    continue;
                }
                p.right = null;
            }
            run = root.val == prev ? run + 1 : 1;
            prev = root.val;
            if (run > best) {
                best = run;
                out.clear();
            }
            if (run == best) out.add(prev);
            root = root.right;
        }
        int[] result = new int[out.size()];
        for (int i = 0; i < result.length; i++)
            result[i] = out.get(i);
        return result;
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
