# 2301. 替换字符后匹配

[力扣中国站原题](https://leetcode.cn/problems/match-substring-after-replacement/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

模式中每个字符至多按给定规则替换一次，判断能否匹配原串里的连续一段。

## 位并行推进所有可能的匹配前缀

用位集记录文本字符能匹配模式的哪些位置。扫描原串时把此前的匹配状态左移，补上从当前位置重新开始的候选，再与当前字符的可匹配位集取交。

## 为什么成立

状态的第 i 位为一，表示刚读完的后缀能匹配模式的前 i+1 位。移动和按位与恰好完成一次扩展，最高位被置一就得到了完整匹配。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def matchReplacement(self, s, sub, mappings):
        base = defaultdict(int)
        for i, ch in enumerate(sub):
            base[ch] |= 1 << i
        masks = base.copy()
        for a, b in mappings:
            masks[b] |= base[a]
        last = 1 << (len(sub) - 1)
        state = 0
        for c in s:
            state = ((state << 1) | 1) & masks[c]
            if state & last:
                return True
        return False
```

时间为 O((n + m + q)⌈m/w⌉)，m 为模式长度，q 为映射数，辅助空间为 O(Σ⌈m/w⌉) 个机器字。

## 边界与验证

替换只从原始字母的位集传播，不能将已有映射串联。零次替换也可匹配。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
