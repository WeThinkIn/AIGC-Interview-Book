# 2018. 判断单词是否能放入填字游戏内

[力扣中国站原题](https://leetcode.cn/problems/check-if-word-can-be-placed-in-crossword/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

判断单词能否沿横向或竖向正反放入填字板，并与已有字母兼容。

## 按障碍分割每行和每列的完整词槽

把每行每列在障碍处拆开，只检查长度刚好等于单词的整段。逐个位置比较原词或反向词，空格允许任意字母。

## 为什么成立

词的两端必须紧邻边界或障碍，所以它必须占满一个连续无障碍段。行列和两个方向正好覆盖四种放置方式，各非空格匹配则可行。

## Python 3 实现

```python
from itertools import chain


class Solution:
    def placeWordInCrossword(self, board, word):
        rev = word[::-1]

        def ok(slot, target):
            return all(x == " " or x == y for x, y in zip(slot, target))

        for row in chain(board, zip(*board)):
            for slot in "".join(row).split("#"):
                if len(slot) == len(word) and (ok(slot, word) or ok(slot, rev)):
                    return True
        return False
```

时间为 O(mn)，辅助空间为 O(m+n)，含列迭代器和临时字符串。

## 边界与验证

空格是待填字符，不能在拆分时去除。比单词更长的空白段也不能只取其中一部分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 枚举 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
