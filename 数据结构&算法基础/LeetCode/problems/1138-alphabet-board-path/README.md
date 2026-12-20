# 1138. 字母板上的路径

[力扣中国站原题](https://leetcode.cn/problems/alphabet-board-path/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

在每行五个字母、最后一行只有 z 的字母板上从 a 出发，用最短操作序列依次选择目标字母。

## 先向上或向左，再向下或向右

由字母的顺序号计算行列坐标。每次先处理向上和向左的移动，再处理向下和向右，最后用感叹号选择当前字母。

## 为什么成立

离开 z 时会先走到完整的一行。进入 z 时会先移动到第零列。每段都只沿必要方向走，恰好达到两个字母间曼哈顿距离的下界。

## Python 3 实现

```python
class Solution:
    def alphabetBoardPath(self, target):
        x = y = 0
        moves = []
        for c in target:
            i, j = divmod(ord(c) - 97, 5)
            moves.append(
                "U" * (x - i) + "L" * (y - j) + "D" * (i - x) + "R" * (j - y) + "!"
            )
            x, y = i, j
        return "".join(moves)
```

时间为 O(n)，辅助空间为 O(n) 拼接缓冲。

## 边界与验证

相同字母连续出现时无需移动，但每次仍要输出一个感叹号。Python 中字符串乘非正整数会得到空串。

本地通过 2 组公开输入和 43 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
