# LCP 80. 生物进化录

[力扣中国站原题](https://leetcode.cn/problems/qoQAMX/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

用零表示添加并进入孩子，一表示返回父节点，求构造指定无序有根树的字典序最小记录。

## 对子树的完整进出编码排序

按节点编号逆序计算每棵子树完整的进入与返回记录。将所有孩子的完整记录升序拼接，两端加上本节点的进入和返回。根节点不写外层标记，最后删去尾部连续返回。

## 为什么成立

每个完整子树编码首次恢复到起始深度时恰好结束，所以两个不同编码不会互为真前缀。兄弟子树按字典序放置能最小化首次分歧处。末尾无需回到根，删去多余返回得到最短的同前缀记录。

## Python 3 实现

```python
class Solution:
    def evolutionaryRecord(self, parents):
        children = [[] for _ in parents]
        for i in range(len(parents) - 1, 0, -1):
            code = "0" + "".join(sorted(children[i])) + "1"
            children[i].clear()
            children[parents[i]].append(code)
        return "".join(sorted(children[0])).rstrip("1")
```

时间为 最坏 O(n² log n)，辅助空间为 O(n)，已拼入父节点的子编码立即释放。

## 边界与验证

父节点编号总小于子节点编号，因此逆序时孩子必已处理。只有根节点时返回空串。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
