# 2182. 构造限制重复的字符串

[力扣中国站原题](https://leetcode.cn/problems/construct-string-with-repeat-limit/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

允许舍弃字符，重排给定字符串，使相同字符的连续长度不超上限且字典序最大。

## 连续取最大字母并用次大字母隔开

从大到小处理有剩余的字母。当前最大字母超过上限时先取满一段，再取一个次大字母隔开，直到最大字母用完或没有分隔字母。

## 为什么成立

字典序首先由最早不同的字符决定。当前能用最大字母时立即用掉一定最优，只有触及限制才需要更小字母，放一个就能恢复最大字母的使用资格。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def repeatLimitedString(self, s, repeatLimit):
        freq = Counter(s)
        chars = sorted(freq)
        ans = []
        while chars:
            ch = chars.pop()
            count = freq[ch]
            while count > repeatLimit:
                ans.append(ch * repeatLimit)
                count -= repeatLimit
                if not chars:
                    return "".join(ans)
                sep = chars[-1]
                ans.append(sep)
                freq[sep] -= 1
                if freq[sep] == 0:
                    chars.pop()
            ans.append(ch * count)
        return "".join(ans)
```

时间为 O(n + Σ log Σ)，Σ 为字母种数，辅助空间为 O(n)。

## 边界与验证

没有更小字母可以隔开时立即结束，多余字母可以舍弃。最后一段恰好达到上限时无需额外分隔。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
