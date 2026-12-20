# LCR 174. 寻找二叉搜索树中的目标节点

[力扣中国站原题](https://leetcode.cn/problems/er-cha-sou-suo-shu-de-di-kda-jie-dian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在二叉搜索树中找到第 cnt 大的员工编号。

## 反向中序遍历到第 cnt 个节点即停止

优先走到当前子树的最右侧，依次访问右子树、根、左子树。每次栈顶节点被取出时减去一个名额，减到零就返回该值。

## 为什么成立

反向中序遍历严格按值从大到小输出。首次走一条高为 h 的路径，此后每个已访问节点出栈一次，剩余栈长度不超过树高。

## Python 3 实现

```python
class Solution:
    def findTargetNode(self, root, cnt):
        stack = []
        while root or stack:
            while root:
                stack.append(root)
                root = root.right
            root = stack.pop()
            cnt -= 1
            if cnt == 0:
                return root.val
            root = root.left
```

时间为 O(h+cnt)，辅助空间为 O(h)。

## 边界与验证

计数从一开始。只在弹出并实际访问节点时扣除名额，不能在沿右链压栈时提前计数。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
