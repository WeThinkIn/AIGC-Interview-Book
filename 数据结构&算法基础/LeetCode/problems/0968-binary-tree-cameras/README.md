# 968. 监控二叉树

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-cameras/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每个摄像头可覆盖自身、父节点与孩子，求覆盖整棵树需要的最少数量。

## 后序遍历将摄像头放在待覆盖节点的父亲

将子树根分为待覆盖、已覆盖、装有摄像头三类。出现待覆盖的孩子就给父节点装摄像头，否则由孩子是否装有摄像头决定当前状态。

## 为什么成立

处理子树时其内部已经覆盖。对尚未覆盖的子根，把给它自身的摄像头移到父节点仍能覆盖它，并可额外覆盖兄弟和上一级，因此优先选择父节点不会增加最少数量。

## Python 3 实现

```python
class Solution:
    def minCameraCover(self, root):
        stack = [(root, False)]
        state = {None: 1}
        count = 0
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.right:
                    stack.append((p.right, False))
                if p.left:
                    stack.append((p.left, False))
            else:
                l = state.pop(p.left) if p.left else 1
                r = state.pop(p.right) if p.right else 1
                if l == 0 or r == 0:
                    count += 1
                    state[p] = 2
                elif l == 2 or r == 2:
                    state[p] = 1
                else:
                    state[p] = 0
        return count + (state[root] == 0)
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

空孩子视为已覆盖。根没有父亲，遍历结束时若仍需覆盖就单独补一个。子状态使用后立即释放。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
