# LCR 151. 彩灯装饰记录 III

[力扣中国站原题](https://leetcode.cn/problems/cong-shang-dao-xia-da-yin-er-cha-shu-iii-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

逐层返回二叉树节点值，相邻两层的读取方向相反。

## 保持层序扩展顺序，只反转奇数层输出

每层始终按从左到右的固定顺序收集节点。若当前已有的结果层数是奇数，就把本层的值列表反转。孩子仍按左后右加入下一层。

## 为什么成立

层序遍历保证分层和每层的初始顺序都正确。仅改变输出数组的顺序不会影响下一层的构造，因此可以独立控制每一层的方向。w 为最大层宽。

## Python 3 实现

```python
class Solution:
    def decorateRecord(self, root):
        if root is None:
            return []
        result, layer = [], [root]
        while layer:
            values = [v.val for v in layer]
            if len(result) % 2:
                values.reverse()
            result.append(values)
            layer = [child for v in layer for child in (v.left, v.right) if child]
        return result
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

若把用于扩展的节点队列也反转，下一层父节点顺序会跟着改变。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
