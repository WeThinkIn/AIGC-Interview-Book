# LCR 145. 判断对称二叉树

[力扣中国站原题](https://leetcode.cn/problems/dui-cheng-de-er-cha-shu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断一棵二叉树能否沿根节点的中轴镜像重合。

## 成对比较镜像位置

用栈保存需要互为镜像的节点对。两者都为空可以继续，只有一个为空就失败。值相同的非空节点再拆成外侧一对和内侧一对。

## 为什么成立

两棵非空子树互为镜像，当且仅当根值相同且两对交叉子树分别互为镜像。逐层检查正好覆盖这些必要且充分的条件。

## Python 3 实现

```python
class Solution:
    def checkSymmetricTree(self, root):
        stack = [(root.left, root.right)] if root else []
        while stack:
            a, b = stack.pop()
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if a.val != b.val:
                return False
            stack.append((a.left, b.right))
            stack.append((a.right, b.left))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

只检查每层的值是否回文，会忽略空孩子方向。两个值相同的右孩子未必互为镜像。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
