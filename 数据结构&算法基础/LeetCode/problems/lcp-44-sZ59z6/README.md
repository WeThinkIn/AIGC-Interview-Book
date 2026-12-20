# LCP 44. 开幕式焰火

[力扣中国站原题](https://leetcode.cn/problems/sZ59z6/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

统计二叉树的节点值一共表示多少种不同颜色。

## 遍历树并按节点值去重

用显式栈逐个访问节点，将遇到的颜色加入集合，最后返回集合大小。

## 为什么成立

从根顺着每条父子边访问下去，每个节点都被检查且只检查一次。集合按颜色保留唯一条目，条目数正好等于颜色数。

## Python 3 实现

```python
class Solution:
    def numColor(self, root):
        colors = set()
        stack = [root] if root else []
        while stack:
            p = stack.pop()
            colors.add(p.val)
            if p.left:
                stack.append(p.left)
            if p.right:
                stack.append(p.right)
        return len(colors)
```

时间为 O(n)，辅助空间为 O(h+u)，h 为树高，u 为颜色数。

## 边界与验证

多个节点可以共享颜色。树的形状只影响遍历顺序，不影响答案。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
