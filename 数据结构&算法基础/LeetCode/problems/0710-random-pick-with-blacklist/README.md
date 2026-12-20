# 710. 黑名单中的随机数

[力扣中国站原题](https://leetcode.cn/problems/random-pick-with-blacklist/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/random-pick-with-blacklist/submissions/764154500/)已核对 68/68 个用例。运行时间 67 ms，击败 **76.47%**，内存 30.1 MB，击败 66.67%。 [查看同语言对比](../../官方判题.md)

等概率抽取零到 n−1 中没有被列入黑名单的整数，尽量减少随机函数调用次数。

## 把低位禁用编号一一映射到高位可选编号

令有效数量为 m。只在零到 m−1 中抽取，把这一区间中的每个禁用数，依次映射到后半段未被禁用的整数。

## 为什么成立

低位区间缺少几个可选数，后半段就恰好多出几个。每个替补只分配一次，构成从 m 个连续编号到全部可选整数的双射。b 是黑名单长度。

## Python 3 实现

```python
from random import randrange


class Solution:
    def __init__(self, n, blacklist):
        self.bound = n - len(blacklist)
        forbidden = set(blacklist)
        self.replacement = {}
        nxt = self.bound
        for x in blacklist:
            if x < self.bound:
                while nxt in forbidden:
                    nxt += 1
                self.replacement[x] = nxt
                nxt += 1

    def pick(self):
        x = randrange(self.bound)
        return self.replacement.get(x, x)
```

时间为 预处理期望 O(b)，抽样期望 O(1)，辅助空间为 O(b)。

## 边界与验证

不能反复抽到黑名单后重试，特别是可选值很少时会浪费大量调用。高位指针始终向前，总扫描长度至多为 b。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
