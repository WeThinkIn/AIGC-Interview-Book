# LCP 64. 二叉树灯饰

[力扣中国站原题](https://leetcode.cn/problems/U7WvvU/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

二叉树中每个开关可翻转自身、整棵子树或自身和直接孩子，求将所有灯关闭的最少按动次数。

## 用两位状态区分祖先翻转与父节点影响

按后序遍历，为每棵子树计算四种外部影响下的最小操作数。第一位记录整棵子树是否反转，第二位记录只有本节点是否额外反转。枚举本地第二、第三开关是否按下。

## 为什么成立

同一个开关按两次会抵消，只需考虑奇偶。给定第二、第三开关的选择，孩子受到的两种影响都已确定，第一开关是否要按也被本节点最终关闭的要求唯一确定。两棵子树可分别取最小值。

## Python 3 实现

```python
class Solution:
    def closeLampInTree(self, root):
        todo = [(root, False)]
        done = []
        while todo:
            node, ready = todo.pop()
            if node is None:
                done.append((0, 0, 0, 0))
            elif not ready:
                todo.extend(((node, True), (node.right, False), (node.left, False)))
            else:
                right = done.pop()
                left = done.pop()
                sums = [x + y for x, y in zip(left, right)]
                dp = []
                for flip in (0, 1):
                    for extra in (0, 1):
                        lit = node.val ^ flip ^ extra
                        v = flip * 2
                        dp.append(
                            min(
                                sums[v] + lit,
                                sums[v + 1] + 2 - lit,
                                sums[v ^ 2] + 2 - lit,
                                sums[(v ^ 2) + 1] + 2 + lit,
                            )
                        )
                done.append(dp)
        return done[0][0]
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

状态按外部整树翻转乘二再加额外翻转编码。使用显式栈处理十万层长链，空子树的四个代价都为零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
