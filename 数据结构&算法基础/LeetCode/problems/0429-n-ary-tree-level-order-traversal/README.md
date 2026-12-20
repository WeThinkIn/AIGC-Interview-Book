# 429. N 叉树的层序遍历

[力扣中国站原题](https://leetcode.cn/problems/n-ary-tree-level-order-traversal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/n-ary-tree-level-order-traversal/submissions/764049081/)已核对 38/38 个用例。运行时间 57 ms，击败 **82.57%**，内存 20.6 MB，击败 94.53%。 [查看同语言对比](../../官方判题.md)

按照从上到下、同层从左到右的顺序输出 N 叉树，每层一组。

## 按父节点出现顺序展开下一层

当前层用数组保存。先收集这一层的值，再按当前节点的顺序把各自的孩子拼成下一层。

## 为什么成立

父节点按层内顺序排列，每组孩子也有固定的先后顺序。按这个顺序拼接，自然保持下一层的从左到右次序。w 是最大层宽。

## Python 3 实现

```python
class Solution:
    def levelOrder(self, root):
        if not root:
            return []
        layer = [root]
        answer = []
        while layer:
            answer.append([node.val for node in layer])
            layer = [child for node in layer for child in node.children]
        return answer
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

空根应返回空数组。机器输入中的空值用于分隔孩子组，传给方法时已经转换成节点。

本地通过 2 组公开输入和 47 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 广度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
