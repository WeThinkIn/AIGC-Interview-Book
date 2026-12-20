# LCR 157. 套餐内商品的排列顺序

[力扣中国站原题](https://leetcode.cn/problems/zi-fu-chuan-de-pai-lie-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定可能含重复字符的商品串，列出全部互不相同的排列。

## 按剩余次数选择下一种商品

统计每种字符还可以使用多少次。递归填充当前空位时，每种仍有余量的字符只尝试一次，返回时恢复计数和路径。

## 为什么成立

同一层按字符分支，同值商品不会重复开分支。不同选择在当前位置已不同，其子树不会生成同一串。每个合法排列都能按它自己的字符顺序走到一个叶子。P 为不同排列数，题设字符数至多为八。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def goodsOrder(self, goods):
        remain = Counter(goods)
        current = []
        out = []

        def build():
            if len(current) == len(goods):
                out.append("".join(current))
                return
            for c in remain:
                if remain[c]:
                    current.append(c)
                    remain[c] -= 1
                    build()
                    remain[c] += 1
                    current.pop()

        build()
        return out
```

时间为 O(nP)，辅助空间为 O(n)。

## 边界与验证

修改计数时保留字典的键，避免迭代时改变字典大小。结果不要求固定次序。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
