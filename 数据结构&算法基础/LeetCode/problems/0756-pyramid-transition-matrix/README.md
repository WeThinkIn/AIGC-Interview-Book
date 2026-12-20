# 756. 金字塔转换矩阵

[力扣中国站原题](https://leetcode.cn/problems/pyramid-transition-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/pyramid-transition-matrix/submissions/764156870/)已核对 67/67 个用例。运行时间 94 ms，击败 **83.61%**，内存 23.7 MB，击败 13.12%。 [查看同语言对比](../../官方判题.md)

依据每对相邻字符允许放置的上层字符，判断能否构造到只剩一项。

## 按整层记忆化枚举下一层

按有序字符对归类可能的顶部字符。对当前行的所有相邻对取候选集合，枚举它们的笛卡尔积，对已经检查的整行缓存结果。

## 为什么成立

确定一整行后，所有上方选择只依赖这一行。每个下一行必须对每个对应字符对作一个合法选择，笛卡尔积正好枚举所有可能。

## Python 3 实现

```python
from collections import defaultdict
from functools import cache
from itertools import product


class Solution:
    def pyramidTransition(self, bottom, allowed):
        options = defaultdict(list)
        for a, b, c in allowed:
            options[a, b].append(c)

        @cache
        def build(row):
            if len(row) == 1:
                return True
            choices = [options[a, b] for a, b in zip(row, row[1:])]
            if not all(choices):
                return False
            return any(build(above) for above in product(*choices))

        return build(tuple(bottom))
```

时间为 O(n·6²ⁿ) 粗略上界，n 为底层宽度，辅助空间为 O(n·6ⁿ) 上界。

## 边界与验证

左右顺序不能交换。某一位置无选项时整行无解，不需要继续生成组合。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
