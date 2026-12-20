# 589. N 叉树的前序遍历

[力扣中国站原题](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/submissions/764148702/)已核对 39/39 个用例。运行时间 59 ms，击败 **69.68%**，内存 20.9 MB，击败 16.49%。 [查看同语言对比](../../官方判题.md)

按先访问根、再依次访问各子树的顺序输出 N 叉树。

## 逆序入栈，按从左到右的顺序访问孩子

弹出一个节点就记录它的值，将它的孩子从右向左压入栈。左侧孩子最后入栈，所以会最先被访问。

## 为什么成立

栈顶始终对应前序遍历接下来需要处理的子树根。当前子树的后代会压在右侧兄弟之前，保证先完成整棵子树。

## Python 3 实现

```python
class Solution:
    def preorder(self, root):
        if not root:
            return []
        stack = [root]
        ans = []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            stack.extend(reversed(node.children))
        return ans
```

时间为 O(n)，辅助空间为 O(n) 最坏情况。

## 对照实现 · 用每层一个迭代器保存遍历进度

显式栈中只保存当前路径上各层的孩子迭代器。取到孩子时立刻输出并进入其下层，迭代器耗尽时才回到父层。

同层孩子按原序依次被取出。一个孩子的所有后代都会在取下一个兄弟之前处理完，因此符合前序遍历。

时间为 O(n)，辅助空间为 O(h)，h 为树高。根有大量孩子时也只需保存一个孩子列表迭代器，不必一次性把所有节点压栈。

```python
class Solution:
    def preorder(self, root):
        if not root:
            return []
        ans = []
        stack = [iter([root])]
        while stack:
            node = next(stack[-1], None)
            if node is None:
                stack.pop()
            else:
                ans.append(node.val)
                if node.children:
                    stack.append(iter(node.children))
        return ans
```

## 边界与验证

直接按自然顺序压入孩子会把同层兄弟的访问顺序反过来。根为空时直接返回空列表。

本地通过 2 组公开输入和 47 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
