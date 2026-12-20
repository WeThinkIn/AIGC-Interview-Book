# LCR 149. 彩灯装饰记录 I

[力扣中国站原题](https://leetcode.cn/problems/cong-shang-dao-xia-da-yin-er-cha-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从上到下、每层从左到右列出二叉树的所有节点值。

## 用结果数组本身保存层序待访问节点

先把根放进列表。遍历列表时依次把每个节点的左孩子与右孩子追加到末尾。节点全部登记后，把列表的每个节点替换成对应的值。

## 为什么成立

子节点只会追加到已经入队的同层节点之后，同一层的孩子又按父节点顺序和左右顺序加入，所以列表恰好是要求的层序。

## Python 3 实现

```python
class Solution:
    def decorateRecord(self, root):
        if root is None:
            return []
        queue = [root]
        for node in queue:
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        for i in range(len(queue)):
            queue[i] = queue[i].val
        return queue
```

时间为 O(n)，辅助空间为 O(1) 不含输出。

## 边界与验证

这里有意遍历增长中的列表，每个孩子只会由它的唯一父节点加入一次。没有额外复制第二份结果。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
