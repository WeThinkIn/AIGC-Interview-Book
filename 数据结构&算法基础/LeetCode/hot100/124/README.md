# 124. 二叉树中的最大路径和

Hot 100 · 第 50 题 · 二叉树

困难 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-maximum-path-sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../236/README.md) · [下一题](../200/README.md)

求二叉树中任一非空简单路径的最大节点和，路径可从任意节点开始和结束。

**数据范围与要求**　树非空，最多 30,000 个节点，节点值在 −1,000 到 1,000 之间。路径至少含一个节点，不能重复经过节点，也不必包含根。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[第四解](focused.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 96.83 个百分点，内存击败率低 33.79 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764029037/) | 97/97 | 14 ms | 13.10% | 23.7 MB | 15.28% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764031745/) | 97/97 | 6 ms | 93.14% | 23.5 MB | 67.77% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764171866/) | 97/97 | 1 ms | 25.19% | 27.4 MB | 50.41% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764187493/) | 97/97 | 1 ms | 25.19% | 27.4 MB | 50.41% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764237552/) | 97/97 | 1 ms | 25.29% | 27.5 MB | 16.77% |
| [C++ · 第四解](focused.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764238089/) | 97/97 | 0 ms | 100.00% | 27.1 MB | 99.83% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764171911/) | 97/97 | 1 ms | 99.22% | 46.2 MB | 5.01% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764187535/) | 97/97 | 4 ms | 2.39% | 46 MB | 38.80% |

</div>

## 全局路径可以分叉，向父节点只能延伸一边

后序计算每个孩子提供的最大单臂贡献。小于零的贡献可以丢弃。以当前节点为最高点时可同时取左右两臂，返回父节点时只能取较大的一臂。

### 手推一例

输入为 `root = [-10,9,20,null,null,15,7]`。树按层列出，null 表示空位。

输出 `42`。

在 20 处可以把左右两侧连起来，得到 15+20+7=42。往父节点上传时只能保留一条分支，最多贡献 20+15=35。经过根的路径无法超过 42。

### 为什么成立

路径经过父边后只能再接一条孩子边，否则会在当前节点形成三叉。每条完整路径都有唯一最高点，将所有节点处的双臂和取最大即可。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

全树为负时仍需选一个节点，因此全局初值取根的值。只能截断孩子贡献，不能允许空路径成为答案。

### 如何选解法

穿过一个节点的完整路径可以同时取左右两条正收益路径，向上返回的路径最多只能取一边。显式后序栈比依赖调用栈更适合很深的树。若全树为负，答案是数值最大的那个节点，所以全局最优值应从一个真实节点开始。

### Python 3 · 基础解

```python
class Solution:
    def maxPathSum(self, root):
        best = root.val
        gain = {}
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = max(0, gain.pop(node.left, 0))
            right = max(0, gain.pop(node.right, 0))
            best = max(best, node.val + left + right)
            gain[node] = node.val + max(left, right)
        return best
```

## 逆序遍历并用栈保存分支贡献

先把根、右、左顺序的遍历结果存入列表，倒序后就是左、右、根。每个节点弹出孩子能向上延伸的非负贡献，用两边之和更新最大路径，再把单边较大贡献传给父节点。

每条简单路径都有一个最高点，最高点两侧可以独立决定是否延伸到左右子树。后序访问确保所有需要的子树结果已在栈顶。

时间为 O(n)，辅助空间为 O(n)。全负树仍需选择一个节点，故最大值从根的值开始。保存整棵树的遍历顺序避免了按节点查表。

### Python 3 · 对照解

```python
class Solution:
    def maxPathSum(self, root):
        order = []
        todo = [root]
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        best = root.val
        gains = []
        for node in reversed(order):
            right = gains.pop() if node.right else 0
            left = gains.pop() if node.left else 0
            through = node.val + left + right
            if through > best:
                best = through
            one = node.val + (left if left > right else right)
            gains.append(one if one > 0 else 0)
        return best
```

## C++ 与 Java 的实现细节

某节点处可以同时接两侧非负贡献更新全局答案，向父节点返回时只能保留较大的一支。全负树仍必须选一个节点。时间 O(n)，递归空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
    int gain(TreeNode* p, int& best) {
        if (!p) return 0;
        int a = max(0, gain(p->left, best)), b = max(0, gain(p->right, best));
        best = max(best, p->val + a + b);
        return p->val + max(a, b);
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = INT_MIN;
        gain(root, best);
        return best;
    }
};
```

## C++ · 用访问阶段保存左右子树的路径和

栈帧记录当前节点、下一个要访问的孩子和左侧贡献。左右子树都返回后，两端非负贡献可以在当前节点相接，但父节点只能继承其中较大的一端。用根值初始化答案，全负树也能选出单个节点。显式栈占 O(h) 空间，时间 O(n)，深链上无需依赖进程递归栈。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxPathSum(TreeNode* root) {
        if (!root) return 0;
        struct Frame {
            TreeNode* node;
            int phase = 0;
            int left = 0;
        };
        vector<Frame> path{{root}};
        int best = root->val, gain = 0;
        while (!path.empty()) {
            Frame& f = path.back();
            TreeNode* x = f.node;
            if (f.phase == 0) {
                f.phase = 1;
                if (x->left) {
                    path.push_back({x->left});
                    continue;
                }
            }
            if (f.phase == 1) {
                if (x->left) f.left = gain;
                f.phase = 2;
                if (x->right) {
                    path.push_back({x->right});
                    continue;
                }
            }
            int right = x->right ? gain : 0;
            best = max(best, x->val + f.left + right);
            gain = max(0, x->val + max(f.left, right));
            path.pop_back();
        }
        return best;
    }
};
```

## C++ · 单孩子路径连续扫描，只在分叉处递归

沿单孩子路径向下时，维护整段和、从段首出发的最大前缀和，以及能接到下一节点的最大非负后缀和。路径若完全落在这段内，就用逐点更新的后缀和结算。遇到分叉点后，完整路径可以连左右两臂，也可以由上方的后缀接一条较大的下臂。返回给父节点的路径必须从段首开始，因此在最大前缀与整段接一臂之间取较大值。全负数时仍逐点考虑非空路径。时间 O(n)，递归辅助空间 O(b+1)，b 为同一路径上的分叉点数，最坏为 O(h)。单链形状只用一层调用。

### C++ · 第三解

```cpp
class Solution {
    int gain(TreeNode* x, int& best) {
        int total = 0, prefix = 0, suffix = 0;
        while ((x->left == nullptr) != (x->right == nullptr)) {
            total += x->val;
            prefix = max(prefix, total);
            suffix += x->val;
            best = max(best, suffix);
            suffix = max(0, suffix);
            x = x->left ? x->left : x->right;
        }
        int left = 0, right = 0;
        if (x->left) {
            left = gain(x->left, best);
            right = gain(x->right, best);
        }
        int down = x->val + max(left, right);
        best = max(best, x->val + left + right);
        best = max(best, suffix + down);
        return max(prefix, total + down);
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = root->val;
        gain(root, best);
        return best;
    }
};
```

## C++ · 一次递归计算相邻两层的贡献

把每个孩子向下能提供的贡献放在本层处理，只对实际存在的孙节点发起下一层递归。每个孩子仍要单独比较穿过自己的左右两段，再把至多一段交给父节点。这样就不会漏掉最高点在奇数层的路径。负贡献传给上层时归零，更新全局答案时却保留节点本身的负值。每个节点处理一次，时间 O(n)。设树高 h，每条路径最多进入 ⌈h/2⌉ 个 descend 调用，辅助空间仍为 O(h)。编译器是否内联局部函数会影响实际栈开销。该写法有利于分叉多的树，长单链可优先考虑第三解。

### C++ · 第四解

```cpp
class Solution {
    int descend(TreeNode* node, int& best) {
        auto branch = [&](TreeNode* child) {
            if (!child) return 0;
            int a = child->left ? descend(child->left, best) : 0;
            int b = child->right ? descend(child->right, best) : 0;
            best = max(best, child->val + a + b);
            return max(0, child->val + max(a, b));
        };
        int left = branch(node->left), right = branch(node->right);
        best = max(best, node->val + left + right);
        return max(0, node->val + max(left, right));
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = root->val;
        descend(root, best);
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private int gain(TreeNode p, int[] best) {
        if (p == null)
            return 0;
        int a = Math.max(0, gain(p.left, best)), b = Math.max(0, gain(p.right, best));
        best[0] = Math.max(best[0], p.val + a + b);
        return p.val + Math.max(a, b);
    }
    public int maxPathSum(TreeNode root) {
        int[] best = {Integer.MIN_VALUE};
        gain(root, best);
        return best[0];
    }
}
```

## Java · 改用显式后序栈应对三万层单链

记录左右子树的访问阶段和已经返回的左侧贡献。离开节点时，用两侧的和更新完整路径，向父节点只上传一侧。栈容量按需翻倍，时间 O(n)，空间 O(h)。这版对线程栈大小没有递归版的要求。

### Java · 对照解

```java
class Solution {
    public int maxPathSum(TreeNode root) {
        TreeNode[] nodes = new TreeNode[16];
        int[] left = new int[16];
        byte[] phase = new byte[16];
        int top = 0, best = Integer.MIN_VALUE, gain = 0;
        nodes[0] = root;
        while (top >= 0) {
            TreeNode p = nodes[top];
            if (phase[top] == 2) {
                int right = p.right == null ? 0 : gain;
                best = Math.max(best, p.val + left[top] + right);
                gain = Math.max(0, p.val + Math.max(left[top], right));
                --top;
                continue;
            }
            TreeNode next;
            if (phase[top]++ == 0)
                next = p.left;
            else {
                left[top] = p.left == null ? 0 : gain;
                next = p.right;
            }
            if (next != null) {
                if (++top == nodes.length) {
                    nodes = Arrays.copyOf(nodes, 2 * top);
                    left = Arrays.copyOf(left, 2 * top);
                    phase = Arrays.copyOf(phase, 2 * top);
                }
                nodes[top] = next;
                phase[top] = 0;
            }
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 46 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、C++ · 第三解 通过 2 + 9 组、C++ · 第四解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 13,740 组输入用于[专项测试](../check_trees.py)。在 Hot 100 目录运行 `python3 -B check_trees.py --only 124` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
